import logging
from dataclasses import dataclass
from typing import List

import torch


@dataclass
class WeMMComponents:
    """WeMM-Embedding (Tencent, Qwen3.5 backbone). The embedding is read from the
    trailing `<embedding>` token and L2-normalized by `WeMMEmbedding.embedding`."""

    model: object
    processor: object
    device: torch.device
    image_patch_size: int

    def encode(self, conversations: List[list]) -> torch.Tensor:
        from qwen_vl_utils import process_vision_info

        texts = [
            self.processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
            for conv in conversations
        ]
        images, _, _ = process_vision_info(
            [list(conv) for conv in conversations],
            image_patch_size=self.image_patch_size,
            return_video_kwargs=True,
            return_video_metadata=True,
        )
        inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True).to(self.device)
        with torch.inference_mode():
            feats = self.model.embedding(**inputs)
        return feats.float()


def build_wemm_components(args, device) -> WeMMComponents:
    from transformers import AutoModel, AutoProcessor

    model_id = getattr(args, "model", None) or "tencent/WeMM-Embedding-2B"
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    logging.info("Loading WeMM-Embedding: %s (dtype=%s)", model_id, dtype)
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_id, trust_remote_code=True, dtype=dtype).to(device).eval()
    vision_config = getattr(model.config, "vision_config", None)
    patch_size = int(getattr(vision_config, "patch_size", 16))
    return WeMMComponents(model=model, processor=processor, device=device, image_patch_size=patch_size)
