"""Native Windows bootstrap with mirror downloads and official torch hash check."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.parse
import urllib.request

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
VENV = PROJECT / ".venv-smoke"
BASE = Path(os.environ["APPDATA"]) / "uv/python/cpython-3.11.16-windows-x86_64-none/python.exe"
PYTHON = VENV / "Scripts/python.exe"
CACHE = PROJECT / ".cache/smoke"
CACHE.mkdir(parents=True, exist_ok=True)

def run(*args):
    print("Running:", *args, flush=True)
    subprocess.run([str(a) for a in args], check=True)

def download(url, target, expected):
    source_url = url
    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    if target.exists() and digest(target) == expected:
        return
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(source_url, headers={"Range": "bytes=0-0"}), timeout=20) as response:
                if response.status != 206:
                    raise RuntimeError("Range not supported")
                total = int(response.headers["Content-Range"].rsplit("/", 1)[1])
                # Signed CDN URLs stay in memory; never print or persist them.
                url = response.geturl()
            break
        except Exception:
            if attempt == 5:
                raise
            time.sleep(min(attempt + 1, 5))
    chunk = 4 * 1024**2
    parts = target.with_suffix(".parts")
    parts.mkdir(exist_ok=True)
    def fetch(start):
        end = min(start + chunk, total) - 1
        part = parts / str(start)
        if part.exists() and part.stat().st_size == end - start + 1:
            return
        for attempt in range(8):
            try:
                request_url = url if attempt % 2 == 0 else source_url
                request = urllib.request.Request(request_url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(request, timeout=20) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{total}":
                        raise RuntimeError("Incorrect Range response")
                    data = response.read()
                if len(data) != end - start + 1:
                    raise RuntimeError("Truncated chunk")
                part.write_bytes(data)
                return
            except Exception:
                if attempt == 7:
                    raise
                time.sleep(min(attempt + 1, 5))
    starts = list(range(0, total, chunk))
    print("Downloading", target.name, f"{total / 2**30:.2f} GiB", flush=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(fetch, start) for start in starts]
        for count, future in enumerate(as_completed(futures), 1):
            future.result()
            if count % 40 == 0 or count == len(starts):
                print(f"Downloaded {count}/{len(starts)} chunks", flush=True)
    with target.open("wb") as stream:
        for start in starts:
            stream.write((parts / str(start)).read_bytes())
    if digest(target) != expected:
        raise RuntimeError("Official SHA256 mismatch")
    print("Official SHA256 verified", flush=True)

def main():
    if not PYTHON.exists():
        run(BASE, "-m", "venv", VENV)
    run(PYTHON, "-m", "pip", "install", "--index-url", "https://mirrors.aliyun.com/pypi/simple/", "uv")
    uv = VENV / "Scripts/uv.exe"
    with urllib.request.urlopen("https://download.pytorch.org/whl/cu128/torch/", timeout=60) as response:
        links = re.findall(r'href="([^"]+)"', response.read().decode())
    link = next(link for link in links if "torch-2.11.0" in link and "cp311" in link and "win_amd64" in link)
    expected = urllib.parse.parse_qs(urllib.parse.urlsplit(link).fragment)["sha256"][0]
    name = urllib.parse.unquote(link.split("#")[0].rsplit("/", 1)[1])
    mirror = "https://mirror.sjtu.edu.cn/pytorch-wheels/cu128/" + urllib.parse.quote(name)
    wheel = CACHE / name
    download(mirror, wheel, expected)
    os.environ["UV_HTTP_TIMEOUT"] = "600"
    os.environ["UV_CONCURRENT_DOWNLOADS"] = "4"
    run(uv, "pip", "install", "--python", PYTHON, "--index-url", "https://mirrors.aliyun.com/pypi/simple/", wheel,
        "-r", HERE / "inference.in")
    lock = subprocess.check_output([str(uv), "pip", "freeze", "--python", str(PYTHON)], text=True)
    (HERE / "requirements.windows.lock.txt").write_text(lock, encoding="utf-8")
    (HERE / "download_sources.windows.json").write_text(json.dumps({
        "official_torch_url": link, "mirror_torch_url": mirror, "torch_sha256": expected,
        "package_index": "https://mirrors.aliyun.com/pypi/simple/"}, indent=2), encoding="utf-8")
    run(PYTHON, "-c", "import torch,transformers; print('torch',torch.__version__,'transformers',transformers.__version__); print('CUDA',torch.cuda.is_available()); print(torch.cuda.get_device_name()); print(torch.ones(1,device='cuda').sum().item())")

if __name__ == "__main__":
    main()
