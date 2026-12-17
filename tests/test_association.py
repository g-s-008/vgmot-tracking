import numpy as np

from vgmot.association import INF_COST, AssocConfig, build_cost, cosine_distance, hungarian, visibility_gate


def test_cosine_distance_range():
    a = np.array([[1, 0.0], [0, 1.0]])
    d = cosine_distance(a, np.array([[1, 0.0], [-1, 0.0]]))
    np.testing.assert_allclose(d, [[0, 1], [0.5, 0.5]])


def test_visibility_gate_shape():
    g = visibility_gate(np.array([0.0, 0.4, 0.6, 0.8, 1.0]), 0.4, 0.8)
    np.testing.assert_allclose(g, [0, 0, 0.5, 1, 1])


def test_vis_gated_falls_back_to_iou_when_hidden():
    trk = np.array([[0, 0, 10, 20.0]])
    det = np.array([[1, 0, 11, 20.0]])
    tf = np.array([[1, 0.0]])
    df = np.array([[0, 1.0]])           # appearance says "different person" (d_app = 0.5)
    cfg = AssocConfig(fusion="vis_gated", lam=0.5, v_low=0.4, v_high=0.8)
    hidden = build_cost(trk, det, cfg, tf, df, det_vis=np.array([0.2]))
    visible = build_cost(trk, det, cfg, tf, df, det_vis=np.array([1.0]))
    iou_only = build_cost(trk, det, AssocConfig(fusion="iou"))
    np.testing.assert_allclose(hidden, iou_only)  # appearance ignored for a hidden crop
    assert visible[0, 0] > hidden[0, 0]           # appearance counts for a visible crop


def test_iou_gate_and_rescue():
    trk = np.array([[0, 0, 10, 20.0]])
    det = np.array([[100, 0, 110, 20.0]])          # far away: IoU = 0
    f = np.array([[1, 0.0]])
    cfg = AssocConfig(fusion="weighted", iou_gate=0.1)
    assert build_cost(trk, det, cfg, f, f)[0, 0] == INF_COST
    cfg.app_rescue_thresh = 0.1                     # identical appearance may re-attach it
    assert build_cost(trk, det, cfg, f, f)[0, 0] < INF_COST


def test_hungarian_threshold():
    cost = np.array([[0.1, 0.9], [0.95, 0.99]])
    m, ur, uc = hungarian(cost, 0.5)
    assert m == [(0, 0)] and ur == [1] and uc == [1]
