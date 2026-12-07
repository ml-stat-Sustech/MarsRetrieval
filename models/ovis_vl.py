import logging
import os
from dataclasses import dataclass
from typing import List

import torch
import torch.nn.functional as F

DEFAULT_SYSTEM = "Represent the user's input."
DEFAULT_TEXT_INSTRUCTION = "Find an image that matches the given text."
DEFAULT_IMAGE_INSTRUCTION = "Find a caption that describes the given image."


@dataclass
class OvisVLComponents:
    """Ovis-VL-Embedding (Qwen3.5 backbone, LM head removed). The embedding is the final-layer
    hidden state at the trailing `<|endoftext|>` token, L2-normalized."""

    model: object
    processor: object
    device: torch.device
    # The retrieval instruction goes on the query side only; candidates use the template default.
    text_instruction: str = DEFAULT_TEXT_INSTRUCTION
    image_instruction: str = DEFAULT_SYSTEM
    image_query_instruction: str = DEFAULT_IMAGE_INSTRUCTION
    text_candidate_instruction: str = DEFAULT_SYSTEM

    def build_conversation(self, content: list, instruction: str) -> list:
        return [
            {"role": "system", "content": [{"type": "text", "text": instruction}]},
            {"role": "user", "content": content},
        ]

    def encode(self, conversations: List[list]) -> torch.Tensor:
        # ms-swift `qwen3_5_emb` template: empty non-thinking assistant turn, then <|endoftext|> is pooled.
        texts = []
        for conv in conversations:
            text = self.processor.apply_chat_template(
                conv, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            if not text.endswith("<think>\n\n</think>\n\n"):
                text += "<think>\n\n</think>\n\n"
            texts.append(text + "<|endoftext|>")
        images = [
            item["image"]
            for conv in conversations
            for message in conv
            for item in message["content"]
            if item.get("type") == "image"
        ]
        inputs = self.processor(
            text=texts, images=images or None, return_tensors="pt", padding=True
        ).to(self.device)
        with torch.inference_mode():
            hidden = self.model.model(**inputs, use_cache=False, return_dict=True).last_hidden_state
        last = inputs["attention_mask"].sum(dim=1) - 1
        feats = hidden[torch.arange(hidden.size(0), device=hidden.device), last]
        return F.normalize(feats.float(), dim=-1)


def build_ovis_vl_components(args, device) -> OvisVLComponents:
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    model_id = getattr(args, "model", None) or "ATH-MaaS/Ovis-VL-Embedding-2B"
    load_kwargs = {} if os.path.isdir(model_id) and not os.path.isfile(
        os.path.join(model_id, "model", "config.json")
    ) else {"subfolder": "model"}
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    logging.info("Loading Ovis-VL-Embedding: %s (dtype=%s)", model_id, dtype)
    processor = AutoProcessor.from_pretrained(model_id, **load_kwargs)
    processor.tokenizer.padding_side = "right"
    model = Qwen3_5ForConditionalGeneration.from_pretrained(model_id, dtype=dtype, **load_kwargs).to(device).eval()
    return OvisVLComponents(
        model=model,
        processor=processor,
        device=device,
        text_instruction=getattr(args, "ovis_vl_text_instruction", None) or DEFAULT_TEXT_INSTRUCTION,
        image_query_instruction=getattr(args, "ovis_vl_image_instruction", None) or DEFAULT_IMAGE_INSTRUCTION,
    )
