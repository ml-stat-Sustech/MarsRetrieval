import logging
import unicodedata
from dataclasses import dataclass
from typing import List

import torch
import torch.nn.functional as F

DEFAULT_SYSTEM = "Represent the user's input."
DEFAULT_TEXT_INSTRUCTION = "Find an image that matches the given text."
DEFAULT_IMAGE_INSTRUCTION = "Find a caption that describes the given image."
# Pixel budget from the official Qwen35Embedder (image factor 32)
MIN_PIXELS = 4 * 32 * 32
MAX_PIXELS = 1800 * 32 * 32


@dataclass
class UEmbedComponents:
    """UEmbed (Alibaba-NLP, Qwen3.5 backbone), dense head only. The tokenizer appends
    `num_eos_tokens` sparse EOS tokens; the dense embedding is the hidden state just before them."""

    model: object
    processor: object
    device: torch.device
    num_eos_tokens: int
    # The retrieval instruction goes on the query side only; candidates use the template default.
    text_instruction: str = DEFAULT_TEXT_INSTRUCTION
    image_instruction: str = DEFAULT_SYSTEM
    image_query_instruction: str = DEFAULT_IMAGE_INSTRUCTION
    text_candidate_instruction: str = DEFAULT_SYSTEM

    def build_conversation(self, content: list, instruction: str) -> list:
        instruction = instruction.strip()
        # Qwen35Embedder.format_model_input terminates instructions with punctuation
        if instruction and not unicodedata.category(instruction[-1]).startswith("P"):
            instruction += "."
        for item in content:
            if item.get("type") == "image":
                item.setdefault("min_pixels", MIN_PIXELS)
                item.setdefault("max_pixels", MAX_PIXELS)
        return [
            {"role": "system", "content": [{"type": "text", "text": instruction}]},
            {"role": "user", "content": content},
        ]

    def encode(self, conversations: List[list]) -> torch.Tensor:
        from qwen_vl_utils.vision_process import process_vision_info

        texts = self.processor.apply_chat_template(conversations, add_generation_prompt=True, tokenize=False)
        images, _, _ = process_vision_info(
            conversations, image_patch_size=16, return_video_metadata=True, return_video_kwargs=True
        )
        inputs = self.processor(
            text=texts, images=images, padding=True, do_resize=False, return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            hidden = self.model(**inputs).last_hidden_state
        mask = inputs["attention_mask"]
        last = (mask.cumsum(dim=1) * mask).argmax(dim=1)
        feats = hidden[torch.arange(hidden.size(0), device=hidden.device), last - self.num_eos_tokens]
        return F.normalize(feats.float(), dim=-1)


def build_uembed_components(args, device) -> UEmbedComponents:
    import json
    from transformers.utils import cached_file
    from transformers import AutoModel, AutoProcessor

    model_id = getattr(args, "model", None) or "Alibaba-NLP/UEmbed-2B"
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    logging.info("Loading UEmbed: %s (dtype=%s)", model_id, dtype)
    with open(cached_file(model_id, "sparse_info.json"), encoding="utf-8") as stream:
        num_eos_tokens = int(json.load(stream).get("num_eos_tokens", 0))
    processor = AutoProcessor.from_pretrained(model_id, padding_side="right")
    model = AutoModel.from_pretrained(model_id, dtype=dtype).to(device).eval()
    return UEmbedComponents(
        model=model,
        processor=processor,
        device=device,
        num_eos_tokens=num_eos_tokens,
        text_instruction=getattr(args, "uembed_text_instruction", None) or DEFAULT_TEXT_INSTRUCTION,
        image_query_instruction=getattr(args, "uembed_image_instruction", None) or DEFAULT_IMAGE_INSTRUCTION,
    )
