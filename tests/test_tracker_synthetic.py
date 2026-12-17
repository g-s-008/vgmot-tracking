"""Synthetic sanity checks of the full tracker (no images, no GPU).

Scene: person A walks left->right in FRONT of person B, who walks right->left.
While they overlap, B's crop mostly shows A, so B's embedding is "contaminated"
(mixed towards A's appearance), exactly what happens with real Re-ID crops.
"""
import numpy as np

from vgmot.association import AssocConfig
from vgmot.tracker import Tracker, TrackerConfig

RNG = np.random.default_rng(0)
DIM = 64
APP_A = RNG.normal(size=DIM)
APP_B = RNG.normal(size=DIM)


def scene(t):
    a = np.array([10 + 4 * t, 100, 50 + 4 * t, 220.0])   # bottom 220: in front
    b = np.array([210 - 4 * t, 90, 250 - 4 * t, 200.0])  # bottom 200: behind
    return a, b


def frame(t, contaminate=True):
    a, b = scene(t)
    inter_w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    overlap = inter_w / 40.0
    fa = APP_A + 0.05 * RNG.normal(size=DIM)
    fb = APP_B + 0.05 * RNG.normal(size=DIM)
    if contaminate:
        fb = (1 - overlap) * fb + overlap * APP_A          # hidden B looks like A
    dets = np.array([[*a, 0.9], [*b, 0.9]])
    return dets, np.stack([fa, fb])


def run(cfg: TrackerConfig, n=50):
    trk = Tracker(cfg)
    ids = []
    for t in range(n):
        dets, feats = frame(t)
        out = trk.update(dets, feats)
        ids.append({round(box[0]): tid for tid, box, _ in out})
    return trk, ids


def cos(u, v):
    return float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))


def _track_of_b(trk):
    # B is the track whose current box is moving left, i.e. negative x-velocity
    return min(trk.tracks, key=lambda t: t.mean[4])


def test_every_policy_runs_and_reports_two_people():
    for fusion in ["iou", "botsort", "weighted", "vis_gated"]:
        for upd in ["always", "conf", "visibility"]:
            cfg = TrackerConfig(feature_update=upd, assoc=AssocConfig(fusion=fusion))
            trk, ids = run(cfg)
            assert len(ids[10]) == 2, (fusion, upd)


def test_visibility_update_protects_appearance_memory():
    """With 'always', B's memory drifts towards A during the occlusion; with 'visibility' it does not."""
    n = 26  # stop while the two people overlap the most
    always, _ = run(TrackerConfig(feature_update="always", feature_momentum=0.8,
                                  assoc=AssocConfig(fusion="weighted")), n)
    gated, _ = run(TrackerConfig(feature_update="visibility", feature_momentum=0.8,
                                 assoc=AssocConfig(fusion="weighted")), n)
    b_always = _track_of_b(always).feature
    b_gated = _track_of_b(gated).feature
    assert cos(b_gated, APP_B) > cos(b_always, APP_B)
    assert cos(b_gated, APP_B) > 0.95
    assert gated.stats["feature_skips"] > 0


def test_empty_frames_are_fine():
    trk = Tracker(TrackerConfig())
    for _ in range(5):
        assert trk.update(np.zeros((0, 5)), None) == []
