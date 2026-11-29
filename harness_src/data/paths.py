"""Resolve processed-data root for local Windows vs amax-lx server."""
from __future__ import annotations

import os
from pathlib import Path

_LOCAL = Path(r"E:/硕士dataset/STA-Net_processed")
_SERVER = Path("/data/lx/STA-Net_processed")


def resolve_data_root(cfg_value: str | Path | None = None) -> Path:
    """Priority: PRIVKD_DATA_ROOT env → first existing default → yaml value → local default."""
    env = os.environ.get("PRIVKD_DATA_ROOT")
    if env:
        return Path(env)
    for candidate in (_SERVER, _LOCAL):
        if candidate.is_dir():
            return candidate
    if cfg_value:
        return Path(cfg_value)
    return _LOCAL
