import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.transforms.functional import to_pil_image

from ..seed16_embedding import Seed16EmbeddingComponents
from .base import ImageEncoderBase


def seed16_embedding_collate(batch):
    images, names = zip(*batch)
    return list(images), list(names)


class Seed16EmbeddingImageEncoder(ImageEncoderBase):
    def __init__(self, components: Seed16EmbeddingComponents):
        super().__init__(preprocess=None, device=torch.device("cpu"))
        self.components = components
        self.collate_fn = seed16_embedding_collate

    def _prepare_images(self, images):
        if torch.is_tensor(images):
            if images.ndim == 3:
                return [to_pil_image(images).convert("RGB")]
            return [to_pil_image(img).convert("RGB") for img in images]
        if not isinstance(images, (list, tuple)):
            images = [images]
        processed = []
        for img in images:
            if isinstance(img, str):
                processed.append(img)
            elif torch.is_tensor(img):
                processed.append(to_pil_image(img).convert("RGB"))
            elif isinstance(img, Image.Image):
                processed.append(img.convert("RGB"))
            else:
                raise TypeError(f"Unsupported image type for Seed1.6 encoder: {type(img)}")
        return processed

    def encode_image(self, images):
        prepared = self._prepare_images(images)
        feats = self.components.encode_image(prepared)
        feats = torch.stack(feats, dim=0)
        feats = F.normalize(feats, p=2, dim=-1)
        return feats
