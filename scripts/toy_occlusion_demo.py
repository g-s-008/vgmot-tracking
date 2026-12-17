"""A 1-minute toy experiment you can run with NO dataset and NO GPU.

It simulates many "two people cross, one walks in front of the other" scenes:
- the person behind is MISSED by the detector while mostly hidden (visibility < 0.3);
- while partly hidden, their embedding is CONTAMINATED by the person in front
  (a weighted mix of both appearances, proportional to the covered area);
- people do not walk at constant speed: each one changes speed at a random
  moment, so the Kalman prediction can be wrong after a long occlusion.

Then it compares association strategies with the same occlusion analysis used on
MOT17. This is a *sanity check of the mechanism*, not a result: real crops,
detectors and crowds are far messier. Report MOT17/MOT20 numbers in the paper.

    python scripts/toy_occlusion_demo.py --scenes 200
"""
import argparse

import numpy as np
from _common import ROOT  # noqa: F401  (adds repo to sys.path)

from vgmot.association import AssocConfig
from vgmot.eval.occlusion_analysis import analyse
from vgmot.geometry import iou_matrix, visibility_scores
from vgmot.tracker import Tracker, TrackerConfig

METHODS = {
    "motion only (IoU)": TrackerConfig(assoc=AssocConfig(fusion="iou")),
    "fixed trust (weighted, always update)": TrackerConfig(
        feature_update="always", assoc=AssocConfig(fusion="weighted", app_rescue_thresh=0.15)),
    "ours (visibility-gated cost + update)": TrackerConfig(
        feature_update="visibility", assoc=AssocConfig(fusion="vis_gated", app_rescue_thresh=0.15)),
}


def make_scene(rng, dim=128, n_frames=80):
    app = rng.normal(size=(2, dim))
    v = rng.uniform(2.0, 5.0, size=2)
    y_front, y_back = 120.0, 120.0 + rng.uniform(-15, 5)
    h_front, h_back = 120.0, rng.uniform(95, 115)
    t_change = rng.integers(20, 60, size=2)
    new_v = v * rng.uniform(0.2, 1.8, size=2)
    xa, xb = 20.0, 400.0
    gt, frames = [], []
    for t in range(1, n_frames + 1):
        xa += v[0] if t < t_change[0] else new_v[0]
        xb -= v[1] if t < t_change[1] else new_v[1]
        a = np.array([xa, y_front, xa + 45, y_front + h_front])
        b = np.array([xb, y_back, xb + 40, y_back + h_back])
        vis = visibility_scores(np.stack([a, b]))
        dets, feats = [], []
        for k, (box, vk) in enumerate(zip((a, b), vis)):
            gt.append([t, k + 1, box[0], box[1], box[2] - box[0], box[3] - box[1], 1, 1, vk])
            if vk < 0.3:
                continue  # detector misses heavily occluded people
            f = app[k] + 0.3 * rng.normal(size=dim)
            if vk < 1.0:
                f = vk * f + (1 - vk) * app[1 - k]  # crop mostly shows the other person
            dets.append([*box + rng.normal(0, 1.5, 4), rng.uniform(0.6, 0.95)])
            feats.append(f)
        frames.append((np.array(dets).reshape(-1, 5), np.array(feats).reshape(-1, dim)))
    return np.array(gt), frames, app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    scenes = [make_scene(rng) for _ in range(args.scenes)]

    print(f"Toy sanity check over {args.scenes} synthetic crossings (NOT a benchmark result)\n")
    print(f"{'method':<40} {'ID switches':>11} {'re-ID after occl.':>18} {'memory purity':>14}")
    for name, cfg in METHODS.items():
        sw, ev, ok, purity = 0, 0, 0, []
        for gt, frames, app in scenes:
            trk, pred = Tracker(cfg), []
            for t, (d, f) in enumerate(frames, start=1):
                for tid, box, s in trk.update(d, f):
                    pred.append([t, tid, box[0], box[1], box[2] - box[0], box[3] - box[1]])
            r = analyse(gt, np.array(pred).reshape(-1, 6), min_gap=3, occ_vis=0.3)
            sw += sum(r["idsw"])
            ev += r["reid_after_occlusion"]["events"]
            ok += r["reid_after_occlusion"]["correct"]
            # memory purity: does each track's stored appearance still look like the person it follows?
            last = gt[gt[:, 0] == gt[:, 0].max()]
            gt_boxes = np.c_[last[:, 2:4], last[:, 2:4] + last[:, 4:6]]
            for t in trk.tracks:
                if t.feature is None:
                    continue
                k = int(np.argmax(iou_matrix(t.box[None], gt_boxes)[0]))
                a = app[int(last[k, 1]) - 1]
                purity.append(float(t.feature @ a / np.linalg.norm(a)))
        pur = f"{np.mean(purity):.3f}" if purity else "n/a"
        print(f"{name:<40} {sw:>11d} {ok:>9d}/{ev:<8d} {pur:>14}")
    print("\nmemory purity = mean cosine(track's stored embedding, true appearance of the person it follows)")


if __name__ == "__main__":
    main()
