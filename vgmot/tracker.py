"""Two-stage tracking-by-detection (ByteTrack-style) with pluggable appearance fusion.

Per frame:
  1. Kalman-predict every track.
  2. Stage 1: match high-score detections to all tracks with the configured cost
     (IoU only, BoT-SORT, weighted, or our visibility-gated fusion).
  3. Stage 2: match low-score detections to the still-unmatched tracks with IoU only
     (ByteTrack's idea: weak boxes are often real, partly hidden people).
  4. Start new tracks from unmatched high-score detections; delete tracks unseen
     for more than ``max_age`` frames.

Appearance memory update policy (``feature_update``):
  ``always``      every matched detection updates the track's embedding
  ``conf``        only detections with score >= conf_update_thresh (original project)
  ``visibility``  OURS: only detections with visibility >= vis_update_thresh, so a
                  track never "learns" the appearance of the person standing in front of it
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .association import AssocConfig, build_cost, hungarian
from .geometry import iou_matrix, visibility_scores
from .kalman import KalmanFilterXYWH
from .track import Track


@dataclass
class TrackerConfig:
    high_thresh: float = 0.5
    low_thresh: float = 0.1
    new_track_thresh: float = 0.6
    max_age: int = 30
    min_hits: int = 2
    second_stage_iou_thresh: float = 0.5   # stage 2 rejects pairs with 1 - IoU above this
    feature_update: str = "always"         # always | conf | visibility
    feature_momentum: float = 0.9
    conf_update_thresh: float = 0.6
    vis_update_thresh: float = 0.7
    visibility_method: str = "pseudo_depth"
    assoc: AssocConfig = field(default_factory=AssocConfig)

    @classmethod
    def from_dict(cls, d: dict) -> "TrackerConfig":
        d = dict(d or {})
        assoc = AssocConfig(**d.pop("assoc", {}))
        return cls(assoc=assoc, **d)


class Tracker:
    def __init__(self, cfg: TrackerConfig):
        self.cfg = cfg
        self.kf = KalmanFilterXYWH()
        self.tracks: list[Track] = []
        self.frame_id = 0
        Track.reset_ids()
        # Diagnostics (useful for the analysis section)
        self.stats = {"stage1_matches": 0, "stage2_matches": 0, "feature_updates": 0, "feature_skips": 0}

    def _feature_ok(self, score: float, vis: float) -> bool:
        p = self.cfg.feature_update
        if p == "always":
            return True
        if p == "conf":
            return score >= self.cfg.conf_update_thresh
        if p == "visibility":
            return vis >= self.cfg.vis_update_thresh
        raise ValueError(f"unknown feature_update policy: {p}")

    def update(self, dets: np.ndarray, feats: np.ndarray | None = None):
        """dets: (N, 5) array [x1, y1, x2, y2, score]; feats: (N, D) or None.

        Returns a list of (track_id, box_xyxy, score) for tracks to report this frame.
        """
        cfg = self.cfg
        self.frame_id += 1
        dets = np.asarray(dets, dtype=float).reshape(-1, 5)
        if feats is not None:
            feats = np.asarray(feats, dtype=float)
            assert len(feats) == len(dets), "one embedding per detection"

        keep = dets[:, 4] >= cfg.low_thresh
        dets = dets[keep]
        feats = feats[keep] if feats is not None else None
        # Visibility is computed among ALL kept detections (weak boxes can still occlude others).
        vis_all = visibility_scores(dets[:, :4], cfg.visibility_method)

        hi = dets[:, 4] >= cfg.high_thresh
        hi_idx = np.nonzero(hi)[0]
        lo_idx = np.nonzero(~hi)[0]

        for t in self.tracks:
            t.predict()

        # ---------------- Stage 1: high-score detections, full cost ----------------
        trk_boxes = np.array([t.box for t in self.tracks]).reshape(-1, 4)
        trk_feats = None
        det_feats = feats[hi_idx] if feats is not None else None
        if feats is not None and len(self.tracks):
            dim = feats.shape[1]
            trk_feats = np.stack([t.feature if t.feature is not None else np.zeros(dim) for t in self.tracks])
        cost = build_cost(trk_boxes, dets[hi_idx, :4], cfg.assoc, trk_feats, det_feats, vis_all[hi_idx])
        if trk_feats is not None and cost.size:
            # tracks without any appearance memory fall back to IoU
            no_feat = np.array([t.feature is None for t in self.tracks])
            if no_feat.any():
                c_iou = build_cost(trk_boxes[no_feat], dets[hi_idx, :4], AssocConfig(fusion="iou", iou_gate=cfg.assoc.iou_gate))
                cost[no_feat] = c_iou
        m1, um_trk, um_det = hungarian(cost, cfg.assoc.match_thresh)
        for ti, dj in m1:
            self._apply(self.tracks[ti], dets, feats, vis_all, hi_idx[dj])
        self.stats["stage1_matches"] += len(m1)

        # ---------------- Stage 2: low-score detections, IoU only ----------------
        # Only tracks that were alive in the previous frame (time_since_update == 1).
        cand = [ti for ti in um_trk if self.tracks[ti].time_since_update == 1]
        if cand and len(lo_idx):
            c_boxes = np.array([self.tracks[ti].box for ti in cand])
            c2 = 1.0 - iou_matrix(c_boxes, dets[lo_idx, :4])
            m2, _, _ = hungarian(c2, cfg.second_stage_iou_thresh)
            for ci, dj in m2:
                self._apply(self.tracks[cand[ci]], dets, feats, vis_all, lo_idx[dj])
            self.stats["stage2_matches"] += len(m2)

        # ---------------- Births and deaths ----------------
        for dj in um_det:
            d = hi_idx[dj]
            if dets[d, 4] >= cfg.new_track_thresh:
                f = feats[d] if (feats is not None and self._feature_ok(dets[d, 4], vis_all[d])) else None
                self.tracks.append(Track(dets[d, :4], dets[d, 4], self.kf, f))
        self.tracks = [t for t in self.tracks if t.time_since_update <= cfg.max_age]

        out = []
        for t in self.tracks:
            if t.time_since_update == 0 and (t.hits >= cfg.min_hits or self.frame_id <= cfg.min_hits):
                out.append((t.id, t.box.copy(), t.score))
        return out

    def _apply(self, track: Track, dets, feats, vis_all, d: int):
        f = None
        if feats is not None:
            if self._feature_ok(dets[d, 4], vis_all[d]):
                f = feats[d]
                self.stats["feature_updates"] += 1
            else:
                self.stats["feature_skips"] += 1
        track.update(dets[d, :4], dets[d, 4], f, self.cfg.feature_momentum)
