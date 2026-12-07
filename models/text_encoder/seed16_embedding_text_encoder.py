import torch
from torch.nn import functional as F

from ..seed16_embedding import Seed16EmbeddingComponents
from .base import TextEncoderBase


class Seed16EmbeddingTextEncoder(TextEncoderBase):
    def __init__(self, components: Seed16EmbeddingComponents):
        self.components = components

    def encode_text(self, prompts):
        if not isinstance(prompts, (list, tuple)):
            prompts = [prompts]
        feats = self.components.encode_text(list(prompts))
        feats = torch.stack(feats, dim=0)
        feats = F.normalize(feats, p=2, dim=-1)
        return feats
