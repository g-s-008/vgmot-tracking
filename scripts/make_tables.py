"""Step 5: collect results/*.json into Markdown tables you can paste into the README.

    python scripts/make_tables.py --bench MOT17-val_half
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLS = ["HOTA", "AssA", "DetA", "IDF1", "MOTA", "IDSW"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    args = ap.parse_args()
    files = sorted((ROOT / "results" / args.bench).glob("*.json"))
    if not files:
        raise SystemExit(f"no results in results/{args.bench}")
    print(f"### Main metrics ({args.bench})\n")
    print("| Experiment | " + " | ".join(COLS) + " | Re-ID after occlusion |")
    print("|---" * (len(COLS) + 2) + "|")
    for f in files:
        r = json.loads(f.read_text())
        m, o = r["metrics"], r["occlusion"]["reid_after_occlusion"]
        vals = [f"{m[c]:.1f}" if isinstance(m.get(c), float) else str(m.get(c, "-")) for c in COLS]
        print(f"| {r['name']} | " + " | ".join(vals) + f" | {o['rate']:.3f} ({o['correct']}/{o['events']}) |")
    r0 = json.loads(files[0].read_text())["occlusion"]
    print(f"\n### ID switches per 1k matched boxes, by GT visibility ({args.bench})\n")
    print("| Experiment | " + " | ".join(r0["bins"]) + " |")
    print("|---" * (len(r0["bins"]) + 1) + "|")
    for f in files:
        r = json.loads(f.read_text())
        print(f"| {r['name']} | " + " | ".join(f"{v:.2f}" for v in r["occlusion"]["idsw_per_1k_tp"]) + " |")


if __name__ == "__main__":
    main()
