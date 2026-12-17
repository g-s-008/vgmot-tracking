"""Step 3: run the tracker from cached detections (+ embeddings). Pure NumPy, runs on a laptop CPU.

    python scripts/run_tracker.py --config configs/experiments/e7_vis_gated_full.yaml
"""
import argparse
import json
import time

import numpy as np
from _common import det_dir, emb_dir, sequences, tracker_dir

from vgmot.config import load_config
from vgmot.geometry import xywh_to_xyxy
from vgmot.io import group_by_frame, load_dets, write_results
from vgmot.tracker import Tracker, TrackerConfig


def run(cfg: dict) -> dict:
    tcfg = TrackerConfig.from_dict(cfg.get("tracker", {}))
    encoder = (cfg.get("reid") or {}).get("encoder")
    out = tracker_dir(cfg)
    stats_all = {}
    t0, n_frames = time.time(), 0
    for seq in sequences(cfg):
        dets = load_dets(det_dir(cfg) / f"{seq.name}.txt")
        feats = np.load(emb_dir(cfg, encoder) / f"{seq.name}.npy").astype(np.float32) if encoder else None
        tracker = Tracker(tcfg)
        rows = []
        for f, idx in group_by_frame(dets, seq.length):
            d = np.zeros((len(idx), 5))
            d[:, :4] = xywh_to_xyxy(dets[idx, 2:6])
            d[:, 4] = dets[idx, 6]
            for tid, box, s in tracker.update(d, feats[idx] if feats is not None else None):
                rows.append((f, tid, *box, s))
        write_results(out / f"{seq.name}.txt", rows)
        stats_all[seq.name] = tracker.stats
        n_frames += seq.length
    fps = n_frames / max(time.time() - t0, 1e-9)
    summary = {"name": cfg["name"], "association_fps": fps, "stats": stats_all, "config": cfg}
    (out.parent / "run_info.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"[{cfg['name']}] wrote {out}  ({fps:.0f} frames/s for association only)")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    run(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
