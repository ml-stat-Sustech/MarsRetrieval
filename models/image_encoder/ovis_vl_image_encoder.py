import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image

from ..ovis_vl import OvisVLComponents
from .base import ImageEncoderBase


def ovis_vl_collate(batch):
    images, names = zip(*batch)
    return list(images), list(names)


class OvisVLImageEncoder(ImageEncoderBase):
    """Image encoder wrapper for Ovis-VL-Embedding."""

    def __init__(self, components: OvisVLComponents):
        super().__init__(preprocess=None, device=components.device)
        self.components = components
        self.collate_fn = ovis_vl_collate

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
                raise TypeError(f"Unsupported image type for Ovis-VL encoder: {type(img)}")
            processed.append(img)
        return processed

    def _encode(self, images, instruction):
        images = self._prepare_images(images)
        conversations = [
            self.components.build_conversation([{"type": "image", "image": img}], instruction)
            for img in images
        ]
        return self.components.encode(conversations)

    def encode_image(self, images):
        """Images as retrieval candidates."""
        return self._encode(images, self.components.image_instruction)

    def encode_image_query(self, images):
        """Images as queries (image-to-text retrieval)."""
        return self._encode(images, self.components.image_query_instruction)
