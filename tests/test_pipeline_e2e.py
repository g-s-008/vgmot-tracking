"""End-to-end: tiny fake MOTChallenge dataset -> oracle detections -> tracker -> occlusion analysis."""
import json

import numpy as np

from vgmot.config import load_config


def make_dataset(root):
    seq = root / "train" / "SYN-01"
    (seq / "gt").mkdir(parents=True)
    (seq / "img1").mkdir()
    (seq / "seqinfo.ini").write_text("[Sequence]\nname=SYN-01\nimDir=img1\nframeRate=30\nseqLength=40\n"
                                     "imWidth=640\nimHeight=480\nimExt=.jpg\n")
    rows = []
    for f in range(1, 41):
        rows.append([f, 1, 10 + 3 * f, 100, 40, 120, 1, 1, 1.0])
        rows.append([f, 2, 400 - 3 * f, 300, 40, 120, 1, 1, 1.0])
    np.savetxt(seq / "gt" / "gt.txt", rows, fmt="%d,%d,%.1f,%.1f,%.1f,%.1f,%d,%d,%.2f", delimiter=",")


def test_e2e(tmp_path):
    import cache_detections
    import evaluate
    import run_tracker

    make_dataset(tmp_path / "SYN")
    base = tmp_path / "cfg.yaml"
    base.write_text(f"""
name: syn_iou
cache_root: {tmp_path}/cache
output_root: {tmp_path}/out
results_root: {tmp_path}/results
dataset: {{name: custom, root: {tmp_path}/SYN, split: full}}
detections: {{source: oracle, tag: oracle}}
reid: {{encoder: null}}
tracker: {{assoc: {{fusion: iou}}}}
""")
    import sys
    sys.argv = ["x", "--config", str(base)]
    cache_detections.main()
    cfg = load_config(base)
    run_tracker.run(cfg)
    res = evaluate.evaluate_cfgs([cfg], use_trackeval=False)["syn_iou"]
    assert res["occlusion"]["idsw"] == [0, 0, 0, 0]
    assert res["occlusion"]["recall"][-1] > 0.95
    json.dumps(res)
