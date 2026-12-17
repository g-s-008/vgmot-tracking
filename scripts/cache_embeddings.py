"""Step 2: compute one appearance embedding per cached detection (row order is preserved).

    python scripts/cache_embeddings.py --config configs/base.yaml --encoder osnet_x1_0 --weights weights/osnet_x1_0_msmt17.pth
"""
import argparse

import numpy as np
from _common import det_dir, emb_dir, sequences

from vgmot.config import load_config
from vgmot.geometry import xywh_to_xyxy
from vgmot.io import group_by_frame, load_dets
from vgmot.reid import TorchEncoder, crop_people


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--shrink", type=float, default=0.0)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    import cv2
    enc = TorchEncoder(args.encoder, weights_path=args.weights)
    out = emb_dir(cfg, args.encoder)
    out.mkdir(parents=True, exist_ok=True)

    for seq in sequences(cfg):
        dets = load_dets(det_dir(cfg) / f"{seq.name}.txt")
        feats = None
        for f, idx in group_by_frame(dets, seq.length):
            if len(idx) == 0:
                continue
            img = cv2.cvtColor(cv2.imread(str(seq.image_path(f))), cv2.COLOR_BGR2RGB)
            e = enc(crop_people(img, xywh_to_xyxy(dets[idx, 2:6]), args.shrink))
            if feats is None:
                feats = np.zeros((len(dets), e.shape[1]), dtype=np.float16)
            feats[idx] = e
        if feats is None:
            feats = np.zeros((0, 1), dtype=np.float16)
        np.save(out / f"{seq.name}.npy", feats)
        print(f"{seq.name}: {feats.shape} -> {out}")


if __name__ == "__main__":
    main()
