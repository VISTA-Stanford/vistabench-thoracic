"""Small helper: record how long a step took and on what hardware, next to its output file."""
from __future__ import annotations

import json
import os
import platform
from pathlib import Path


def hardware() -> dict:
    info = {"cpu": platform.processor() or platform.machine(), "cpu_cores": os.cpu_count(), "gpu": None}
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return info


def write_meta(out: str | Path, **fields) -> None:
    """Writes <out>.meta.json with the given fields plus the hardware."""
    Path(f"{out}.meta.json").write_text(json.dumps({**fields, "hardware": hardware()}, indent=1))
