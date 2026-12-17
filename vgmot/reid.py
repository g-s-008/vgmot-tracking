"""Appearance encoders: turn a person crop into an embedding vector.

The research question is partly *which kind* of appearance feature a tracker
needs, so we compare encoders trained with very different objectives:

=====================  ============================================  ============
name                   trained on / objective                        dim
=====================  ============================================  ============
resnet50_imagenet      ImageNet classification (generic objects)     2048
swin_s_imagenet        ImageNet classification (the original repo)   768
dinov2_vits14          self-supervised, 142M curated images          384
osnet_x1_0             person Re-ID (Market-1501 / MSMT17)           512
=====================  ============================================  ============

Only OSNet has ever seen the task "are these two crops the same person?".
"""
from __future__ import annotations

import numpy as np

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def crop_people(frame_rgb: np.ndarray, boxes_xyxy: np.ndarray, shrink: float = 0.0) -> list[np.ndarray]:
    """Cut boxes out of an RGB frame. ``shrink`` trims a fraction of each side
    (the original project used 0.1 to reduce background)."""
    H, W = frame_rgb.shape[:2]
    crops = []
    for x1, y1, x2, y2 in boxes_xyxy:
        w, h = x2 - x1, y2 - y1
        x1, x2 = x1 + shrink * w, x2 - shrink * w
        y1, y2 = y1 + shrink * h, y2 - shrink * h
        xa, ya = int(max(0, np.floor(x1))), int(max(0, np.floor(y1)))
        xb, yb = int(min(W, np.ceil(x2))), int(min(H, np.ceil(y2)))
        if xb - xa < 2 or yb - ya < 2:
            crops.append(np.zeros((8, 4, 3), dtype=np.uint8))
        else:
            crops.append(frame_rgb[ya:yb, xa:xb])
    return crops


class TorchEncoder:
    """Generic wrapper: backbone without its classifier + resize + ImageNet normalisation."""

    def __init__(self, name: str, device: str | None = None, batch_size: int = 64, weights_path: str | None = None):
        import torch
        import torchvision
        from torchvision.transforms import v2

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.name = name
        size = (256, 128)  # person-shaped input (H, W), standard in Re-ID

        if name == "resnet50_imagenet":
            m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
            m.fc = torch.nn.Identity()
        elif name == "swin_s_imagenet":
            m = torchvision.models.swin_s(weights=torchvision.models.Swin_S_Weights.IMAGENET1K_V1)
            m.head = torch.nn.Identity()
            size = (224, 224)
        elif name == "dinov2_vits14":
            m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
            size = (224, 112)  # multiples of the 14-pixel patch size
        elif name == "osnet_x1_0":
            # Needs: pip install git+https://github.com/KaiyangZhou/deep-person-reid
            # and Re-ID weights from the torchreid model zoo (e.g. osnet_x1_0 trained on MSMT17).
            from torchreid.utils import FeatureExtractor
            self._torchreid = FeatureExtractor(model_name="osnet_x1_0", model_path=weights_path or "",
                                               device=self.device)
            self.model = None
            return
        else:
            raise ValueError(f"unknown encoder {name}")

        self._torchreid = None
        self.model = m.eval().to(self.device)
        self.tf = v2.Compose([
            v2.ToImage(), v2.Resize(size, antialias=True), v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        if len(crops) == 0:
            return np.zeros((0, 1), dtype=np.float32)
        if self._torchreid is not None:
            return self._torchreid(list(crops)).cpu().numpy().astype(np.float32)
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(crops), self.batch_size):
                batch = torch.stack([self.tf(c) for c in crops[i:i + self.batch_size]]).to(self.device)
                out.append(self.model(batch).float().cpu().numpy())
        return np.concatenate(out).astype(np.float32)
