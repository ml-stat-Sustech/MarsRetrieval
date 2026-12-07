from ..uembed import UEmbedComponents
from .base import TextEncoderBase


class UEmbedTextEncoder(TextEncoderBase):
    """Text encoder wrapper for UEmbed; the query instruction is the system prompt."""

    def __init__(self, components: UEmbedComponents):
        self.components = components
        self.device = components.device

    def _encode(self, prompts, instruction):
        if not isinstance(prompts, (list, tuple)):
            prompts = [prompts]
        conversations = [
            self.components.build_conversation([{"type": "text", "text": text}], instruction)
            for text in prompts
        ]
        return self.components.encode(conversations)

    def encode_text(self, prompts):
        """Text as queries (text-to-image retrieval)."""
        return self._encode(prompts, self.components.text_instruction)

    def encode_text_candidate(self, prompts):
        """Text as retrieval candidates (image-to-text retrieval)."""
        return self._encode(prompts, self.components.text_candidate_instruction)
