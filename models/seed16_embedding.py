import base64
import concurrent.futures
import hashlib
import io
import logging
import mimetypes
import os
import time
from dataclasses import dataclass
from typing import List, Optional

import requests
import torch
from PIL import Image

DEFAULT_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
DEFAULT_ENDPOINT_PATH = "/embeddings/multimodal"


def _resolve_endpoint_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    if url.endswith("/embeddings/multimodal") or url.endswith("/responses"):
        return url
    return url + DEFAULT_ENDPOINT_PATH


def _format_auth_header(api_key: str) -> str:
    key = api_key.strip()
    if key.lower().startswith("bearer "):
        return key
    return f"Bearer {key}"


def _image_to_data_url(image) -> str:
    if isinstance(image, str):
        mime_type, _ = mimetypes.guess_type(image)
        if mime_type is None:
            mime_type = "image/png"
        with open(image, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime_type};base64,{encoded}"

    if not isinstance(image, Image.Image):
        raise TypeError(f"Unsupported image input type: {type(image)}")

    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


@dataclass
class Seed16EmbeddingComponents:
    model_name: str
    base_url: str
    api_key: str
    dimensions: int
    batch_size: int = 16
    timeout: int = 120
    max_retries: int = 5
    retry_backoff: float = 1.5
    cache_dir: Optional[str] = None

    @property
    def endpoint_url(self) -> str:
        return _resolve_endpoint_url(self.base_url)

    def _cache_path(self, prefix: str, key: str, instruction: Optional[str] = None) -> Optional[str]:
        if not self.cache_dir:
            return None
        cache_key = f"{self.model_name}::{self.dimensions}::{instruction or ''}::{prefix}::{key}"
        digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
        return os.path.join(self.cache_dir, f"{prefix}_{digest}.pt")

    def _post_embedding(self, content_item: dict, instruction: Optional[str] = None) -> torch.Tensor:
        headers = {
            "Content-Type": "application/json",
            "Authorization": _format_auth_header(self.api_key),
        }
        payload = {
            "model": self.model_name,
            "input": [content_item],
            "encoding_format": "float",
            "dimensions": self.dimensions,
            "sparse_embedding": {"type": "disabled"},
        }
        if instruction:
            payload["instructions"] = instruction

        last_err = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = requests.post(self.endpoint_url, headers=headers, json=payload, timeout=self.timeout)
                response.raise_for_status()
                raw_data = response.json()["data"]
                embedding = raw_data["embedding"] if isinstance(raw_data, dict) else raw_data[0]["embedding"]
                return torch.tensor(embedding, dtype=torch.float32)
            except requests.exceptions.RequestException as exc:
                last_err = exc
                if attempt == self.max_retries:
                    break
                sleep_s = self.retry_backoff ** (attempt - 1)
                logging.warning(
                    "Seed1.6 embedding API request failed on attempt %s/%s: %s. Retrying in %.1fs",
                    attempt,
                    self.max_retries,
                    exc,
                    sleep_s,
                )
                time.sleep(sleep_s)
        raise last_err

    def encode_text(self, texts: List[str], instruction: Optional[str] = None):
        if not texts:
            return []
        outputs: List[Optional[torch.Tensor]] = [None] * len(texts)
        pending = []
        cache_hits = 0
        for idx, text in enumerate(texts):
            cache_path = self._cache_path("text", text, instruction=instruction)
            if cache_path and os.path.exists(cache_path):
                outputs[idx] = torch.load(cache_path, map_location="cpu")
                cache_hits += 1
            else:
                pending.append((idx, text, cache_path))

        if cache_hits:
            logging.info("Seed1.6 text cache hit: %s/%s", cache_hits, len(texts))
        if pending:
            logging.info("Seed1.6 text cache miss: %s/%s", len(pending), len(texts))

        if pending:
            max_workers = min(max(1, self.batch_size), len(pending))
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_map = {
                    executor.submit(self._post_embedding, {"type": "text", "text": text}, instruction): (idx, cache_path)
                    for idx, text, cache_path in pending
                }
                for future in concurrent.futures.as_completed(future_map):
                    idx, cache_path = future_map[future]
                    tensor = future.result()
                    outputs[idx] = tensor
                    if cache_path:
                        torch.save(tensor.cpu(), cache_path)
        return [tensor for tensor in outputs if tensor is not None]

    def encode_image(self, images, instruction: Optional[str] = None):
        if not images:
            return []
        max_workers = min(max(1, self.batch_size), len(images))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    self._post_embedding,
                    {"type": "image_url", "image_url": {"url": _image_to_data_url(image)}},
                    instruction,
                )
                for image in images
            ]
            return [future.result() for future in futures]


def build_seed16_embedding_components(args, device) -> Seed16EmbeddingComponents:
    del device
    model_id = getattr(args, "model", None) or "doubao-embedding-vision-251215"
    base_url = (
        getattr(args, "seed16_base_url", None)
        or os.getenv("SEED_EMBEDDING_BASE_URL")
        or os.getenv("ARK_BASE_URL")
        or DEFAULT_BASE_URL
    )
    dimensions = int(getattr(args, "seed16_embedding_dimensions", 1024) or 1024)
    batch_size = int(getattr(args, "batch_size_database", 16) or 16)
    base_cache_dir = getattr(args, "db_dir", None) or getattr(args, "output_dir", None)
    cache_dir = None
    if base_cache_dir:
        cache_dir = os.path.join(base_cache_dir, "query_cache", "seed16_embedding_text")
        os.makedirs(cache_dir, exist_ok=True)
    api_key = os.getenv("SEED_EMBEDDING_API_KEY") or os.getenv("ARK_API_KEY")
    if not api_key:
        raise EnvironmentError("Set SEED_EMBEDDING_API_KEY (or ARK_API_KEY) before running Seed16Embedding.")

    logging.info(
        "Using Seed1.6 embedding API model: %s (endpoint=%s, dimensions=%s, batch_size=%s)",
        model_id,
        _resolve_endpoint_url(base_url),
        dimensions,
        batch_size,
    )
    return Seed16EmbeddingComponents(
        model_name=model_id,
        base_url=base_url,
        api_key=api_key,
        dimensions=dimensions,
        batch_size=batch_size,
        cache_dir=cache_dir,
    )
