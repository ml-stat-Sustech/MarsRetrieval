from ..wemm import WeMMComponents
from .base import TextEncoderBase


class WeMMTextEncoder(TextEncoderBase):
    """Text encoder wrapper for WeMM-Embedding (no task instruction; the model card defines none)."""

    def __init__(self, components: WeMMComponents):
        self.components = components
        self.device = components.device

    def encode_text(self, prompts):
        if not isinstance(prompts, (list, tuple)):
            prompts = [prompts]
        conversations = [[{"role": "user", "content": [{"type": "text", "text": text}]}] for text in prompts]
        return self.components.encode(conversations)
