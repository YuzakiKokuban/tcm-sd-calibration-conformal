import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from tcm_sd_lab.data.dataset import sha256

ROOT = Path(__file__).resolve().parents[3]


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def write_lines(path, items):
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        for item in items:
            stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")


def revision():
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                capture_output=True, check=True, timeout=5)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def source_manifest():
    relative_paths = [path.relative_to(ROOT) for path in ROOT.glob("src/tcm_sd_lab/**/*.py")]
    if (ROOT / "pyproject.toml").is_file():
        relative_paths.append(Path("pyproject.toml"))
    if not relative_paths:
        raise RuntimeError("Source checkout required for provenance")
    files = {path.as_posix(): sha256(ROOT / path) for path in sorted(relative_paths)}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return files, digest


def new_run(parent, is_synthetic):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    origin = "synthetic" if is_synthetic else "authorized"
    run = Path(parent) / f"uq-{origin}-{stamp}-{uuid4().hex[:8]}"
    run.mkdir(parents=True, mode=0o700, exist_ok=False)
    for child in ("logs", "figures"):
        (run / child).mkdir(mode=0o700)
    return run


def environment(is_synthetic):
    return {
        "is_synthetic": is_synthetic,
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "compute_device": "cpu",
        "packages": {name: importlib.metadata.version(name)
                     for name in ("tcm-sd-lab", "numpy", "scipy", "scikit-learn",
                                  "matplotlib", "psutil", "threadpoolctl")},
    }
