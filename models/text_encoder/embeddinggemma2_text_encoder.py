from ..embeddinggemma2 import EmbeddingGemma2Components
from .base import TextEncoderBase


class EmbeddingGemma2TextEncoder(TextEncoderBase):
    """Text encoder wrapper for EmbeddingGemma 2 (query/document prefixes from the model card)."""

    def __init__(self, components: EmbeddingGemma2Components):
        self.components = components
        self.device = components.device

    def _encode(self, prompts, prefix):
        if not isinstance(prompts, (list, tuple)):
            prompts = [prompts]
        return self.components.encode([[{"type": "text", "text": prefix + text}] for text in prompts])

    def encode_text(self, prompts):
        """Text as queries (text-to-image retrieval)."""
        return self._encode(prompts, self.components.text_query_prefix)

    def encode_text_candidate(self, prompts):
        """Text as retrieval candidates (image-to-text retrieval)."""
        return self._encode(prompts, self.components.text_candidate_prefix)
