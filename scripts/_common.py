"""Shared path conventions so every script agrees on where things live."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgmot.data import list_sequences  # noqa: E402


def bench(cfg: dict) -> str:
    return f"{cfg['dataset']['name']}-{cfg['dataset']['split']}"


def det_dir(cfg: dict) -> Path:
    return ROOT / cfg.get("cache_root", "cache") / "dets" / bench(cfg) / cfg["detections"]["tag"]


def emb_dir(cfg: dict, encoder: str) -> Path:
    return ROOT / cfg.get("cache_root", "cache") / "emb" / bench(cfg) / cfg["detections"]["tag"] / encoder


def tracker_dir(cfg: dict) -> Path:
    return ROOT / cfg.get("output_root", "outputs") / "trackers" / bench(cfg) / cfg["name"] / "data"


def gt_root(cfg: dict) -> Path:
    return ROOT / cfg.get("output_root", "outputs") / "gt"


def results_path(cfg: dict) -> Path:
    return ROOT / cfg.get("results_root", "results") / bench(cfg) / f"{cfg['name']}.json"


def sequences(cfg: dict):
    d = cfg["dataset"]
    return list_sequences(ROOT / d["root"] if not Path(d["root"]).is_absolute() else d["root"], d["name"], d["split"])
