import logging
from dataclasses import dataclass
from typing import List

import torch
import torch.nn.functional as F

# Prefixes from the model card; images take no prefix.
TEXT_QUERY_PREFIX = "task: search result | query: "
TEXT_CANDIDATE_PREFIX = "title: none | text: "


@dataclass
class EmbeddingGemma2Components:
    """EmbeddingGemma 2 (Google DeepMind), 768-d. Loaded directly with transformers to reproduce
    the shipped sentence-transformers pipeline: chat template -> mean pooling over all tokens
    (`include_prompt: true`) -> L2 normalize."""

    model: object
    processor: object
    device: torch.device
    text_query_prefix: str = TEXT_QUERY_PREFIX
    text_candidate_prefix: str = TEXT_CANDIDATE_PREFIX

    def encode(self, contents: List[list]) -> torch.Tensor:
        conversations = [[{"role": "user", "content": content}] for content in contents]
        inputs = self.processor.apply_chat_template(
            conversations, tokenize=True, return_dict=True, return_tensors="pt", padding=True
        ).to(self.device)
        with torch.inference_mode():
            hidden = self.model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        feats = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return F.normalize(feats.float(), dim=-1)


def build_embeddinggemma2_components(args, device) -> EmbeddingGemma2Components:
    from transformers import AutoModel, AutoProcessor

    model_id = getattr(args, "model", None) or "google/embeddinggemma-2"
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    logging.info("Loading EmbeddingGemma 2: %s (dtype=%s)", model_id, dtype)
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, dtype=dtype).to(device).eval()
    return EmbeddingGemma2Components(model=model, processor=processor, device=device)
