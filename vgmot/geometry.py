"""Box geometry utilities. All boxes are float arrays in xyxy (x1, y1, x2, y2) unless noted."""
from __future__ import annotations

import numpy as np


def xywh_to_xyxy(b: np.ndarray) -> np.ndarray:
    b = np.asarray(b, dtype=float).copy()
    b[..., 2] = b[..., 0] + b[..., 2]
    b[..., 3] = b[..., 1] + b[..., 3]
    return b


def xyxy_to_xywh(b: np.ndarray) -> np.ndarray:
    b = np.asarray(b, dtype=float).copy()
    b[..., 2] = b[..., 2] - b[..., 0]
    b[..., 3] = b[..., 3] - b[..., 1]
    return b


def area(b: np.ndarray) -> np.ndarray:
    b = np.asarray(b, dtype=float)
    return np.clip(b[..., 2] - b[..., 0], 0, None) * np.clip(b[..., 3] - b[..., 1], 0, None)


def intersection_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    return np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    inter = intersection_matrix(a, b)
    union = area(a)[:, None] + area(b)[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def visibility_scores(boxes: np.ndarray, method: str = "pseudo_depth") -> np.ndarray:
    """Estimate how *visible* (un-occluded) each detected box is, in [0, 1].

    This is the key signal of the proposed method. It needs no extra network:

    - ``pseudo_depth``: in typical surveillance / street footage the camera looks
      down at a ground plane, so a box whose bottom edge is lower in the image is
      closer to the camera (cf. the pseudo-depth idea of SparseTrack). A box j is
      occluded only by boxes k that are *in front of it* (y2_k > y2_j). Visibility
      is 1 - (fraction of j's area covered by the union of those occluders), where
      the union is approximated by the max single-occluder coverage plus a
      rasterised union when several occluders overlap.
    - ``symmetric``: ignore depth ordering; any overlap counts as occlusion.

    Returns an array of shape (N,).
    """
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    n = len(boxes)
    if n == 0:
        return np.zeros(0)
    if n == 1:
        return np.ones(1)
    inter = intersection_matrix(boxes, boxes)
    np.fill_diagonal(inter, 0.0)
    if method == "pseudo_depth":
        bottoms = boxes[:, 3]
        in_front = bottoms[None, :] > bottoms[:, None]  # [j, k]: k is in front of j
        inter = inter * in_front
    elif method != "symmetric":
        raise ValueError(f"unknown visibility method: {method}")

    areas = np.maximum(area(boxes), 1e-9)
    vis = np.ones(n)
    for j in range(n):
        occluders = np.nonzero(inter[j] > 0)[0]
        if len(occluders) == 0:
            continue
        if len(occluders) == 1:
            covered = inter[j, occluders[0]]
        else:
            covered = _union_coverage(boxes[j], boxes[occluders])
        vis[j] = 1.0 - min(covered / areas[j], 1.0)
    return vis


def _union_coverage(target: np.ndarray, occluders: np.ndarray, grid: int = 32) -> float:
    """Area of target covered by the union of occluders, via a grid x grid raster."""
    x1, y1, x2, y2 = target
    w, h = max(x2 - x1, 1e-9), max(y2 - y1, 1e-9)
    xs = x1 + (np.arange(grid) + 0.5) * w / grid
    ys = y1 + (np.arange(grid) + 0.5) * h / grid
    gx, gy = np.meshgrid(xs, ys)
    covered = np.zeros_like(gx, dtype=bool)
    for ox1, oy1, ox2, oy2 in occluders:
        covered |= (gx >= ox1) & (gx <= ox2) & (gy >= oy1) & (gy <= oy2)
    return float(covered.mean() * w * h)
