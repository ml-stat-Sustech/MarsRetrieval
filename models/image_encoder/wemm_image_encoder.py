import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image

from ..wemm import WeMMComponents
from .base import ImageEncoderBase


def wemm_collate(batch):
    images, names = zip(*batch)
    return list(images), list(names)


class WeMMImageEncoder(ImageEncoderBase):
    """Image encoder wrapper for WeMM-Embedding."""

    def __init__(self, components: WeMMComponents):
        super().__init__(preprocess=None, device=components.device)
        self.components = components
        self.collate_fn = wemm_collate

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
                raise TypeError(f"Unsupported image type for WeMM encoder: {type(img)}")
            processed.append(img)
        return processed

    def encode_image(self, images):
        images = self._prepare_images(images)
        conversations = [[{"role": "user", "content": [{"type": "image", "image": img}]}] for img in images]
        return self.components.encode(conversations)
