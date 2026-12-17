"""Reading / writing detections, embeddings and tracking results."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def save_dets(path: str | Path, dets: np.ndarray):
    """MOT det format: frame, -1, x, y, w, h, score  (sorted by frame)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, dets, fmt=["%d", "%d", "%.2f", "%.2f", "%.2f", "%.2f", "%.4f"], delimiter=",")


def load_dets(path: str | Path) -> np.ndarray:
    d = np.loadtxt(path, delimiter=",", ndmin=2)
    return d.reshape(-1, 7) if d.size else np.zeros((0, 7))


def group_by_frame(rows: np.ndarray, n_frames: int):
    """Yield (frame, row_indices) for frames 1..n_frames, including empty frames."""
    frames = rows[:, 0].astype(int) if len(rows) else np.zeros(0, int)
    order = np.argsort(frames, kind="stable")
    frames_sorted = frames[order]
    for f in range(1, n_frames + 1):
        lo, hi = np.searchsorted(frames_sorted, [f, f + 1])
        yield f, order[lo:hi]


def write_results(path: str | Path, rows: list[tuple]):
    """rows: (frame, id, x1, y1, x2, y2, score) -> MOTChallenge result file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for fr, tid, x1, y1, x2, y2, s in rows:
            f.write(f"{int(fr)},{int(tid)},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{s:.3f},-1,-1,-1\n")
