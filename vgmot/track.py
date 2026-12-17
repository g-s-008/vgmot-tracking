"""A single track: Kalman state + appearance memory + bookkeeping."""
from __future__ import annotations

import numpy as np

from .association import l2_normalize
from .kalman import KalmanFilterXYWH


def xyxy_to_cxcywh(b):
    x1, y1, x2, y2 = b
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=float)


def cxcywh_to_xyxy(z):
    cx, cy, w, h = z[:4]
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=float)


class Track:
    _next_id = 1

    @classmethod
    def reset_ids(cls):
        cls._next_id = 1

    def __init__(self, box_xyxy, score, kf: KalmanFilterXYWH, feature=None):
        self.kf = kf
        self.mean, self.cov = kf.initiate(xyxy_to_cxcywh(box_xyxy))
        self.id = Track._next_id
        Track._next_id += 1
        self.score = float(score)
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.feature = None if feature is None else l2_normalize(feature)
        self.n_feature_updates = 0 if feature is None else 1

    @property
    def box(self) -> np.ndarray:
        return cxcywh_to_xyxy(self.mean)

    def predict(self):
        if self.time_since_update > 0:
            self.mean[6:8] = 0.0  # do not let the height keep growing for lost tracks (common trick)
        self.mean, self.cov = self.kf.predict(self.mean, self.cov)
        self.age += 1
        self.time_since_update += 1

    def update(self, box_xyxy, score, feature=None, momentum: float = 0.9):
        self.mean, self.cov = self.kf.update(self.mean, self.cov, xyxy_to_cxcywh(box_xyxy))
        self.score = float(score)
        self.hits += 1
        self.time_since_update = 0
        if feature is not None:
            f = l2_normalize(feature)
            if self.feature is None:
                self.feature = f
            else:
                # Exponential moving average of the appearance (the track's "memory" of what it looks like)
                self.feature = l2_normalize(momentum * self.feature + (1.0 - momentum) * f)
            self.n_feature_updates += 1
