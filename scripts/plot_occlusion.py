"""Figure: ID switches per 1k matched boxes, split by how visible the person was.

    python scripts/plot_occlusion.py --bench MOT17-val_half --names e0_iou_only e5_botsort_osnet e9_ours_full
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--out", default="results/figures/idsw_by_visibility.png")
    args = ap.parse_args()
    data = [json.loads((ROOT / "results" / args.bench / f"{n}.json").read_text()) for n in args.names]
    bins = data[0]["occlusion"]["bins"]
    x = np.arange(len(bins))
    w = 0.8 / len(data)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for i, r in enumerate(data):
        ax.bar(x + i * w - 0.4 + w / 2, r["occlusion"]["idsw_per_1k_tp"], w, label=r["name"])
    ax.set_xticks(x, bins)
    ax.set_xlabel("ground-truth visibility of the person")
    ax.set_ylabel("ID switches / 1k matched boxes")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print("saved", out)


if __name__ == "__main__":
    main()
