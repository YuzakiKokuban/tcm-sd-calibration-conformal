"""Fetch training packages absent from the mirror using official PyPI hashes."""
import json
from pathlib import Path
import urllib.request
from bootstrap_windows import download

dest = Path(__file__).resolve().parents[2] / ".cache/train27/wheels"
dest.mkdir(parents=True, exist_ok=True)
for name in ["unsloth", "unsloth-zoo"]:
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/2026.11.13/json", timeout=60) as response:
        metadata = json.load(response)
    wheel = next(f for f in metadata["urls"] if f["filename"].endswith(".whl"))
    download(wheel["url"], dest / wheel["filename"], wheel["digests"]["sha256"])
    (dest / (name + ".source.json")).write_text(json.dumps(wheel, indent=2), encoding="utf-8")
