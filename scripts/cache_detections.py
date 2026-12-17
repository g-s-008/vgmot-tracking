"""Step 1: run the detector once and cache boxes, so tracker experiments take seconds, not hours.

    python scripts/cache_detections.py --config configs/base.yaml                       # YOLO
    python scripts/cache_detections.py --config configs/base.yaml detections.source=oracle detections.tag=oracle
"""
import argparse

import numpy as np
from _common import det_dir, sequences

from vgmot.config import load_config
from vgmot.data import oracle_detections
from vgmot.io import save_dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    dcfg = cfg["detections"]
    out = det_dir(cfg)

    model = None
    if dcfg["source"] == "yolo":
        from ultralytics import YOLO
        model = YOLO(dcfg.get("model", "yolo11x.pt"))

    for seq in sequences(cfg):
        if dcfg["source"] == "oracle":
            dets = oracle_detections(seq)
        elif dcfg["source"] == "yolo":
            rows = []
            for f in range(1, seq.length + 1):
                r = model.predict(str(seq.image_path(f)), classes=[0], conf=dcfg.get("conf", 0.05),
                                  iou=dcfg.get("nms_iou", 0.7), imgsz=dcfg.get("imgsz", 1280), verbose=False)[0]
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                xyxy = r.boxes.xyxy.cpu().numpy()
                conf = r.boxes.conf.cpu().numpy()
                for (x1, y1, x2, y2), s in zip(xyxy, conf):
                    rows.append([f, -1, x1, y1, x2 - x1, y2 - y1, s])
            dets = np.array(rows).reshape(-1, 7)
        else:
            raise ValueError(dcfg["source"])
        save_dets(out / f"{seq.name}.txt", dets)
        print(f"{seq.name}: {len(dets)} detections over {seq.length} frames -> {out}")


if __name__ == "__main__":
    main()
