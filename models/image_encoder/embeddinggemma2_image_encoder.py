import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image

from ..embeddinggemma2 import EmbeddingGemma2Components
from .base import ImageEncoderBase


def embeddinggemma2_collate(batch):
    images, names = zip(*batch)
    return list(images), list(names)


class EmbeddingGemma2ImageEncoder(ImageEncoderBase):
    """Image encoder wrapper for EmbeddingGemma 2."""

    def __init__(self, components: EmbeddingGemma2Components):
        super().__init__(preprocess=None, device=components.device)
        self.components = components
        self.collate_fn = embeddinggemma2_collate

    def _prepare_images(self, images):
        if not isinstance(images, (list, tuple)):
            images = [images]
        processed = []
        for img in images:
            if isinstance(img, str):
                img = Image.open(img).convert("RGB")
            elif torch.is_tensor(img):
                img = to_pil_image(img).convert("RGB")
            elif isinstance(img, Image.Image):
                img = img.convert("RGB")
            else:
                raise TypeError(f"Unsupported image type for EmbeddingGemma 2 encoder: {type(img)}")
            processed.append(img)
        return processed

    def encode_image(self, images):
        """Images take no prefix, so queries and candidates share the same embedding."""
        return self.components.encode([[{"type": "image", "image": img}] for img in self._prepare_images(images)])
