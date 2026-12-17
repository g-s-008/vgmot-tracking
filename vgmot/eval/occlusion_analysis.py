"""Occlusion-stratified analysis: *where* do identity errors happen?

Standard metrics give one number per dataset. To test our hypothesis we need to
know whether identity errors concentrate on occluded people. MOT17/MOT20 GT has a
per-box visibility value in [0, 1], so we can:

1. Match GT and predicted boxes in every frame (Hungarian, IoU >= 0.5), the same
   way CLEAR-MOT does.
2. Count an ID switch when a GT person is matched to a different predicted ID
   than last time, and record that person's visibility at that moment.
3. Re-ID after occlusion: whenever a GT person is invisible to the tracker
   (unmatched, or visibility < ``occ_vis``) for at least ``min_gap`` frames and is
   matched again afterwards, check whether the tracker gave them their *old* ID back.
   This is exactly the situation appearance features are supposed to fix.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..geometry import iou_matrix, xywh_to_xyxy

DEFAULT_BINS = (0.0, 0.25, 0.5, 0.75, 1.0001)


def analyse(gt: np.ndarray, pred: np.ndarray, bins=DEFAULT_BINS, iou_thr: float = 0.5,
            occ_vis: float = 0.2, min_gap: int = 10) -> dict:
    """gt rows: frame,id,x,y,w,h,considered,class,vis (pedestrians only); pred rows: frame,id,x,y,w,h,..."""
    nb = len(bins) - 1
    gt_count = np.zeros(nb, int)
    tp_count = np.zeros(nb, int)
    idsw = np.zeros(nb, int)

    last_pred = {}                     # gt_id -> last matched pred id
    gap_len = defaultdict(int)         # gt_id -> current run of "lost" frames
    id_before_gap = {}                 # gt_id -> pred id before the current gap
    reid_total, reid_correct = 0, 0

    frames = np.union1d(gt[:, 0], pred[:, 0]).astype(int) if len(pred) else np.unique(gt[:, 0]).astype(int)
    for f in frames:
        g = gt[gt[:, 0] == f]
        p = pred[pred[:, 0] == f] if len(pred) else np.zeros((0, 6))
        vis = g[:, 8] if g.shape[1] > 8 else np.ones(len(g))
        b = np.clip(np.digitize(vis, bins) - 1, 0, nb - 1)
        np.add.at(gt_count, b, 1)

        matched = {}
        if len(g) and len(p):
            ious = iou_matrix(xywh_to_xyxy(g[:, 2:6]), xywh_to_xyxy(p[:, 2:6]))
            r, c = linear_sum_assignment(-ious)
            for ri, ci in zip(r, c):
                if ious[ri, ci] >= iou_thr:
                    matched[ri] = int(p[ci, 1])

        for gi in range(len(g)):
            gid = int(g[gi, 1])
            if gi in matched:
                tp_count[b[gi]] += 1
                pid = matched[gi]
                if gid in last_pred and last_pred[gid] != pid:
                    idsw[b[gi]] += 1
                last_pred[gid] = pid
                if vis[gi] >= occ_vis:
                    # person is clearly visible and tracked again: did they get their old ID back?
                    if gap_len[gid] >= min_gap and gid in id_before_gap:
                        reid_total += 1
                        reid_correct += int(id_before_gap[gid] == pid)
                    gap_len[gid] = 0
                    id_before_gap[gid] = pid
                else:
                    gap_len[gid] += 1
            else:
                gap_len[gid] += 1

    labels = [f"[{bins[i]:.2f},{min(bins[i + 1], 1.0):.2f}]" for i in range(nb)]
    return {
        "bins": labels,
        "gt_boxes": gt_count.tolist(),
        "recall": (tp_count / np.maximum(gt_count, 1)).tolist(),
        "idsw": idsw.tolist(),
        "idsw_per_1k_tp": (1000 * idsw / np.maximum(tp_count, 1)).tolist(),
        "reid_after_occlusion": {"events": reid_total,
                                 "correct": reid_correct,
                                 "rate": reid_correct / reid_total if reid_total else float("nan")},
    }
