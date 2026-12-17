"""MOTChallenge-format datasets (MOT17, MOT20; DanceTrack uses the same layout).

Layout expected on disk (as downloaded from motchallenge.net)::

    <root>/train/<SEQ>/img1/000001.jpg
    <root>/train/<SEQ>/gt/gt.txt         frame,id,x,y,w,h,considered,class,visibility
    <root>/train/<SEQ>/seqinfo.ini

Test-set ground truth is private, so -- like ByteTrack, OC-SORT and most papers --
we split every *training* sequence in time: the first half (``train_half``) is used
for tuning hyper-parameters, the second half (``val_half``) only for final numbers.
Frames inside a half are renumbered from 1.
"""
from __future__ import annotations

import configparser
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# MOT17 ships every sequence three times (DPM / FRCNN / SDP public detections) with
# identical images and GT. We keep one copy.
MOT17_TRAIN = ["MOT17-02", "MOT17-04", "MOT17-05", "MOT17-09", "MOT17-10", "MOT17-11", "MOT17-13"]
MOT20_TRAIN = ["MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"]


@dataclass
class Sequence:
    name: str
    path: Path
    length: int        # frames in the chosen split
    first_frame: int   # original frame number of local frame 1
    width: int
    height: int
    fps: float

    def image_path(self, local_frame: int) -> Path:
        return self.path / "img1" / f"{self.first_frame + local_frame - 1:06d}.jpg"


def _seqinfo(seq_dir: Path) -> dict:
    cp = configparser.ConfigParser()
    cp.read(seq_dir / "seqinfo.ini")
    s = cp["Sequence"]
    return {"length": int(s["seqLength"]), "width": int(s["imWidth"]), "height": int(s["imHeight"]),
            "fps": float(s.get("frameRate", 30))}


def split_range(length: int, split: str) -> tuple[int, int]:
    """Return (first_frame, n_frames) in original numbering."""
    half = length // 2
    if split == "train_half":
        return 1, half
    if split == "val_half":
        return half + 1, length - half
    if split == "full":
        return 1, length
    raise ValueError(f"unknown split {split}")


def list_sequences(root: str | Path, dataset: str, split: str = "val_half") -> list[Sequence]:
    root = Path(root)
    if dataset == "MOT17":
        dirs = [root / "train" / f"{s}-FRCNN" for s in MOT17_TRAIN]
        names = MOT17_TRAIN
    elif dataset == "MOT20":
        dirs = [root / "train" / s for s in MOT20_TRAIN]
        names = MOT20_TRAIN
    else:  # generic: every folder in <root>/<split-folder>
        sub = "val" if dataset.lower() == "dancetrack" else "train"
        dirs = sorted(p for p in (root / sub).iterdir() if (p / "img1").is_dir())
        names = [d.name for d in dirs]
    seqs = []
    for name, d in zip(names, dirs):
        info = _seqinfo(d)
        first, n = split_range(info["length"], split if dataset in ("MOT17", "MOT20") else "full")
        seqs.append(Sequence(name, d, n, first, info["width"], info["height"], info["fps"]))
    return seqs


def load_gt(seq: Sequence, pedestrians_only: bool = True) -> np.ndarray:
    """GT rows for this split with local frame numbers.

    Columns: frame, id, x, y, w, h, considered, class, visibility.
    """
    gt = np.loadtxt(seq.path / "gt" / "gt.txt", delimiter=",", ndmin=2)
    lo, hi = seq.first_frame, seq.first_frame + seq.length - 1
    gt = gt[(gt[:, 0] >= lo) & (gt[:, 0] <= hi)].copy()
    gt[:, 0] -= seq.first_frame - 1
    if pedestrians_only and gt.shape[1] >= 8:
        gt = gt[(gt[:, 6] == 1) & (gt[:, 7] == 1)]
    return gt


def oracle_detections(seq: Sequence) -> np.ndarray:
    """Use ground-truth boxes as perfect detections (score 1).

    This removes the detector from the experiment so that differences between
    association methods are caused by association alone.
    Rows: frame, -1, x, y, w, h, score  (MOT det format).
    """
    gt = load_gt(seq)
    out = np.zeros((len(gt), 7))
    out[:, 0] = gt[:, 0]
    out[:, 1] = -1
    out[:, 2:6] = gt[:, 2:6]
    out[:, 6] = 1.0
    return out[np.argsort(out[:, 0], kind="stable")]
