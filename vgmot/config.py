"""Tiny YAML config system: files may inherit from a parent with ``_base_: other.yaml``,
and any key can be overridden from the command line as ``key.sub=value``."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml


def _merge(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("_base_", None)
    own_name = cfg.pop("name", None)          # names are never inherited from a parent file
    if base:
        cfg = _merge(load_config(path.parent / base), cfg)
    cfg["name"] = own_name or path.stem
    for ov in overrides or []:
        key, value = ov.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    return cfg
