import numpy as np

from vgmot.eval.occlusion_analysis import analyse


def gt_row(f, i, x, vis=1.0):
    return [f, i, x, 0, 10, 20, 1, 1, vis]


def test_counts_switch_in_right_bin():
    gt = np.array([gt_row(1, 1, 0), gt_row(2, 1, 0, vis=0.1), gt_row(3, 1, 0)])
    pr = np.array([[1, 7, 0, 0, 10, 20], [2, 8, 0, 0, 10, 20], [3, 8, 0, 0, 10, 20]])
    r = analyse(gt, pr)
    assert r["idsw"] == [1, 0, 0, 0]       # the switch happened while visibility was 0.1
    assert r["recall"][3] == 1.0


def test_reid_after_occlusion():
    # person visible (id 5), hidden for 12 frames, comes back with the SAME id -> correct re-ID
    gt = [gt_row(1, 1, 0)] + [gt_row(f, 1, 0, vis=0.05) for f in range(2, 14)] + [gt_row(14, 1, 0)]
    pr = [[1, 5, 0, 0, 10, 20], [14, 5, 0, 0, 10, 20]]
    r = analyse(np.array(gt), np.array(pr), min_gap=10)
    assert r["reid_after_occlusion"] == {"events": 1, "correct": 1, "rate": 1.0}
    pr[-1][1] = 6  # comes back with a NEW id -> failed re-ID
    r = analyse(np.array(gt), np.array(pr), min_gap=10)
    assert r["reid_after_occlusion"]["correct"] == 0
