"""Step 4: score one or more experiments with TrackEval + our occlusion analysis.

    python scripts/evaluate.py --configs configs/experiments/*.yaml
"""
import argparse
import json

import numpy as np
from _common import bench, gt_root, results_path, sequences, tracker_dir

from vgmot.config import load_config
from vgmot.data import load_gt
from vgmot.eval.occlusion_analysis import analyse


def evaluate_cfgs(cfgs: list[dict], use_trackeval: bool = True) -> dict:
    """Score every config; returns {name: result dict} and writes results/<bench>/<name>.json."""
    all_res = {}
    # group by benchmark (all experiments in one call usually share it)
    groups = {}
    for c in cfgs:
        groups.setdefault(bench(c), []).append(c)

    for b, group in groups.items():
        c0 = group[0]
        seqs = sequences(c0)
        std = {}
        if use_trackeval:
            from vgmot.eval.trackeval_runner import run_trackeval, write_gt_folder
            seqmap = write_gt_folder(gt_root(c0), c0["dataset"]["name"], c0["dataset"]["split"], seqs, load_gt)
            std = run_trackeval(gt_root(c0), tracker_dir(c0).parents[1].parent, c0["dataset"]["name"],
                                c0["dataset"]["split"], [c["name"] for c in group], seqmap)
        gts = {s.name: load_gt(s) for s in seqs}
        for c in group:
            gt_all, pr_all, offset = [], [], 0
            for s in seqs:   # concatenate sequences with disjoint frame/ID ranges
                g = gts[s.name].copy()
                p = np.loadtxt(tracker_dir(c) / f"{s.name}.txt", delimiter=",", ndmin=2)
                p = p.reshape(-1, 10) if p.size else np.zeros((0, 10))
                g[:, 0] += offset
                g[:, 1] += offset * 10_000
                p[:, 0] += offset
                p[:, 1] += offset * 10_000
                gt_all.append(g)
                pr_all.append(p)
                offset += s.length + 1
            occ = analyse(np.concatenate(gt_all), np.concatenate(pr_all))
            res = {"name": c["name"], "benchmark": b, "metrics": std.get(c["name"], {}), "occlusion": occ}
            path = results_path(c)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(res, indent=2))
            m = res["metrics"]
            all_res[c["name"]] = res
            print(f"{c['name']:<32} HOTA {m.get('HOTA', float('nan')):5.1f}  IDF1 {m.get('IDF1', float('nan')):5.1f}"
                  f"  IDSW {m.get('IDSW', -1):5d}  ReID-after-occl {occ['reid_after_occlusion']['rate']:.3f}")
    return all_res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--no-trackeval", action="store_true", help="only run the occlusion analysis")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    evaluate_cfgs([load_config(c, args.overrides) for c in args.configs], not args.no_trackeval)


if __name__ == "__main__":
    main()
