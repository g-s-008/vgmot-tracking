"""Run the official TrackEval code (HOTA, CLEAR/MOTA, Identity/IDF1) on our results.

Install: pip install git+https://github.com/JonathonLuiten/TrackEval.git
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _numpy_compat():
    # TrackEval uses np.float / np.int / np.bool, removed in NumPy >= 1.24.
    for name, typ in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, name):
            setattr(np, name, typ)


def write_gt_folder(gt_root: Path, benchmark: str, split: str, seqs, load_gt_fn):
    """Write split-specific GT in the folder layout TrackEval expects."""
    bench_dir = gt_root / f"{benchmark}-{split}"
    for seq in seqs:
        d = bench_dir / seq.name
        (d / "gt").mkdir(parents=True, exist_ok=True)
        gt = load_gt_fn(seq, pedestrians_only=False)
        np.savetxt(d / "gt" / "gt.txt", gt, fmt="%d,%d,%.2f,%.2f,%.2f,%.2f,%d,%d,%.5f")
        (d / "seqinfo.ini").write_text(
            "[Sequence]\n"
            f"name={seq.name}\nimDir=img1\nframeRate={seq.fps:g}\nseqLength={seq.length}\n"
            f"imWidth={seq.width}\nimHeight={seq.height}\nimExt=.jpg\n")
    seqmap = gt_root / "seqmaps" / f"{benchmark}-{split}.txt"
    seqmap.parent.mkdir(parents=True, exist_ok=True)
    seqmap.write_text("name\n" + "".join(f"{s.name}\n" for s in seqs))
    return seqmap


def run_trackeval(gt_root: Path, trackers_root: Path, benchmark: str, split: str, tracker_names: list[str],
                  seqmap: Path) -> dict:
    """Returns {tracker_name: {metric: value}} for the COMBINED sequences."""
    _numpy_compat()
    import trackeval

    eval_cfg = trackeval.Evaluator.get_default_eval_config()
    eval_cfg.update({"USE_PARALLEL": False, "PRINT_CONFIG": False, "PRINT_RESULTS": False,
                     "TIME_PROGRESS": False, "OUTPUT_DETAILED": True, "PLOT_CURVES": False})
    ds_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds_cfg.update({"GT_FOLDER": str(gt_root), "TRACKERS_FOLDER": str(trackers_root), "BENCHMARK": benchmark,
                   "SPLIT_TO_EVAL": split, "TRACKERS_TO_EVAL": tracker_names, "SEQMAP_FILE": str(seqmap),
                   "PRINT_CONFIG": False})
    evaluator = trackeval.Evaluator(eval_cfg)
    dataset = trackeval.datasets.MotChallenge2DBox(ds_cfg)
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    res, _ = evaluator.evaluate([dataset], metrics)
    out = {}
    for name in tracker_names:
        comb = res["MotChallenge2DBox"][name]["COMBINED_SEQ"]["pedestrian"]
        out[name] = {
            "HOTA": float(np.mean(comb["HOTA"]["HOTA"])) * 100,
            "DetA": float(np.mean(comb["HOTA"]["DetA"])) * 100,
            "AssA": float(np.mean(comb["HOTA"]["AssA"])) * 100,
            "MOTA": float(comb["CLEAR"]["MOTA"]) * 100,
            "IDF1": float(comb["Identity"]["IDF1"]) * 100,
            "IDSW": int(comb["CLEAR"]["IDSW"]),
            "FP": int(comb["CLEAR"]["CLR_FP"]),
            "FN": int(comb["CLEAR"]["CLR_FN"]),
            "Frag": int(comb["CLEAR"]["Frag"]),
        }
    return out
