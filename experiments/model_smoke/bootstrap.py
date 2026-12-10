"""Prepare an isolated WSL environment; never modify the system Python."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import urllib.request
import zipfile

os.environ.setdefault("UV_HTTP_TIMEOUT", "600")
os.environ.setdefault("UV_CONCURRENT_DOWNLOADS", "2")

ROOT = Path.home() / ".local/share/tcm-sd-smoke"
ROOT.mkdir(parents=True, exist_ok=True)
uv = ROOT / "uv"
if not uv.exists():
    with urllib.request.urlopen("https://pypi.org/pypi/uv/json", timeout=60) as response:
        info = json.load(response)
    wheel = next(item for item in info["urls"] if item["filename"].endswith("manylinux_2_17_x86_64.manylinux2014_x86_64.whl"))
    with urllib.request.urlopen(wheel["url"], timeout=120) as response:
        blob = response.read()
    if hashlib.sha256(blob).hexdigest() != wheel["digests"]["sha256"]:
        raise RuntimeError("uv wheel hash mismatch")
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        binary = next(name for name in archive.namelist() if name.endswith("/uv"))
        uv.write_bytes(archive.read(binary))
    uv.chmod(0o755)

def run(*args):
    print("Running:", *args, flush=True)
    subprocess.run([str(arg) for arg in args], check=True)

run(uv, "--version")
env = ROOT / "venv"
if not (env / "bin/python").exists():
    run(uv, "venv", "--python", "3.11", env)
python = env / "bin/python"
run(uv, "pip", "install", "--python", python, "torch>=2.7,<3", "--index-url", "https://download.pytorch.org/whl/cu128")
run(uv, "pip", "install", "--python", python, "transformers>=5.2,<6", "accelerate>=1,<2", "safetensors", "Pillow")
lock = subprocess.check_output([str(uv), "pip", "freeze", "--python", str(python)], text=True)
Path(__file__).with_name("requirements.lock.txt").write_text(lock, encoding="utf-8")
run(python, "-c", "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__); print('CUDA', torch.cuda.is_available()); print(torch.cuda.get_device_name()); print(torch.ones(1, device='cuda').sum().item())")
