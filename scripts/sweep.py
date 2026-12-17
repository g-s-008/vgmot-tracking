"""Hyper-parameter sweep for the visibility gate, on the TUNING split (train_half) only.

Never tune on val_half: that would leak the test data into our design choices.

    python scripts/sweep.py --config configs/experiments/e9_ours_full.yaml
"""
import argparse
import itertools
import json

from _common import ROOT
from evaluate import evaluate_cfgs
from run_tracker import run

from vgmot.config import load_config

GRID = {
    "tracker.assoc.v_low": [0.2, 0.3, 0.4, 0.5],
    "tracker.assoc.v_high": [0.6, 0.7, 0.8, 0.9],
    "tracker.vis_update_thresh": [0.5, 0.6, 0.7, 0.8],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*", help="e.g. dataset.root=/content/data/MOT17")
    args = ap.parse_args()
    cfgs = []
    for values in itertools.product(*GRID.values()):
        ov = [f"{k}={v}" for k, v in zip(GRID, values)]
        if values[0] >= values[1]:
            continue
        tag = "sweep_" + "_".join(f"{v:g}" for v in values)
        cfg = load_config(args.config, args.overrides + ov + ["dataset.split=train_half", f"name={tag}"])
        run(cfg)
        cfgs.append(cfg)
    res = evaluate_cfgs(cfgs)
    ranked = sorted(res.values(), key=lambda r: -r["metrics"]["HOTA"])
    table = [{"name": r["name"], "HOTA": r["metrics"]["HOTA"], "IDF1": r["metrics"]["IDF1"]} for r in ranked]
    out = ROOT / "results" / "sweep_train_half.json"
    out.write_text(json.dumps(table, indent=2))
    print("best on train_half:", table[0], "\nfull ranking ->", out)


if __name__ == "__main__":
    main()
