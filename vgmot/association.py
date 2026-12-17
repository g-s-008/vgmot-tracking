"""Cost matrices and Hungarian matching between tracks and detections.

Four ways of building the cost C[i, j] (track i, detection j), all in [0, 1]:

``iou``        C = 1 - IoU                                   (motion only, like SORT/ByteTrack)
``botsort``    C = min(1 - IoU, gated 0.5 * d_app)           (BoT-SORT; what the original project used)
``weighted``   C = lam * d_app + (1 - lam) * (1 - IoU)       (fixed trust in appearance, like DeepSORT/FairMOT)
``vis_gated``  same as weighted, but lam_j = lam * g(v_j)   (OURS: trust appearance only when the
               detection crop is visible, i.e. not covered by people in front of it)

d_app is the cosine distance between L2-normalised Re-ID embeddings.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import iou_matrix

INF_COST = 1e5


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine distance in [0, 1] (we map 1 - cos from [0, 2] to [0, 1])."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    sim = l2_normalize(a) @ l2_normalize(b).T
    return np.clip((1.0 - sim) / 2.0, 0.0, 1.0)


def visibility_gate(vis: np.ndarray, v_low: float, v_high: float) -> np.ndarray:
    """Piecewise-linear trust g(v): 0 below v_low, 1 above v_high, linear in between."""
    if v_high <= v_low:
        return (vis >= v_high).astype(float)
    return np.clip((np.asarray(vis) - v_low) / (v_high - v_low), 0.0, 1.0)


@dataclass
class AssocConfig:
    fusion: str = "iou"            # iou | botsort | weighted | vis_gated
    match_thresh: float = 0.8      # reject a Hungarian pair whose cost is above this
    iou_gate: float = 0.1          # pairs with IoU below this are not allowed ...
    app_rescue_thresh: float = 0.0 # ... unless d_app is below this (0 disables; lets lost tracks re-attach)
    lam: float = 0.5               # weight of appearance in weighted / vis_gated
    v_low: float = 0.4             # vis_gated: below this visibility, appearance is ignored
    v_high: float = 0.8            # vis_gated: above this visibility, appearance gets full weight lam
    botsort_theta_app: float = 0.125  # BoT-SORT appearance gate (0.25 in [0,2] cosine units)
    botsort_theta_iou: float = 0.5    # BoT-SORT IoU gate


def build_cost(track_boxes: np.ndarray, det_boxes: np.ndarray, cfg: AssocConfig,
               track_feats: np.ndarray | None = None, det_feats: np.ndarray | None = None,
               det_vis: np.ndarray | None = None) -> np.ndarray:
    ious = iou_matrix(track_boxes, det_boxes)
    d_iou = 1.0 - ious
    if ious.size == 0:
        return d_iou

    use_app = cfg.fusion != "iou" and track_feats is not None and det_feats is not None
    if not use_app:
        cost = d_iou.copy()
        cost[ious < cfg.iou_gate] = INF_COST
        return cost

    d_app = cosine_distance(track_feats, det_feats)

    if cfg.fusion == "botsort":
        gated = np.ones_like(d_app)
        ok = (d_app < cfg.botsort_theta_app) & (d_iou < cfg.botsort_theta_iou)
        gated[ok] = 0.5 * d_app[ok]
        cost = np.minimum(d_iou, gated)
        cost[ious < cfg.iou_gate] = INF_COST
        return cost

    if cfg.fusion == "weighted":
        lam = np.full(d_app.shape[1], cfg.lam)
    elif cfg.fusion == "vis_gated":
        if det_vis is None:
            raise ValueError("vis_gated fusion needs detection visibility scores")
        lam = cfg.lam * visibility_gate(det_vis, cfg.v_low, cfg.v_high)
    else:
        raise ValueError(f"unknown fusion: {cfg.fusion}")

    cost = lam[None, :] * d_app + (1.0 - lam[None, :]) * d_iou
    allowed = ious >= cfg.iou_gate
    if cfg.app_rescue_thresh > 0:
        # Appearance may re-attach a track whose predicted box drifted away (long occlusion),
        # but only for detections we actually trust appearance on (lam_j > 0).
        allowed |= (d_app < cfg.app_rescue_thresh) & (lam[None, :] > 0)
    cost[~allowed] = INF_COST
    return cost


def hungarian(cost: np.ndarray, thresh: float):
    """Return (matches, unmatched_rows, unmatched_cols) with matches as a list of (row, col)."""
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))
    rows, cols = linear_sum_assignment(cost)
    matches = [(r, c) for r, c in zip(rows, cols) if cost[r, c] <= thresh]
    matched_r = {r for r, _ in matches}
    matched_c = {c for _, c in matches}
    return (matches,
            [r for r in range(n_rows) if r not in matched_r],
            [c for c in range(n_cols) if c not in matched_c])
