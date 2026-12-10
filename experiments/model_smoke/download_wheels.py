"""Network workaround: range-download locked wheels and verify publisher hashes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import os
from pathlib import Path
import re
import sys
import time
import tomllib
import urllib.parse
import urllib.request

root = (Path(r"\\wsl.localhost\Ubuntu-26.10\home\kokuban\.local\share\tcm-sd-smoke")
        if os.name == "nt" else Path.home() / ".local/share/tcm-sd-smoke")
lock = tomllib.loads((root / (sys.argv[1] if len(sys.argv) > 1 else "pylock.torch.toml")).read_text())
cache = (Path(r"\\wsl.localhost\Ubuntu-26.10\home\kokuban\.cache\uv\archive-v0")
         if os.name == "nt" else Path.home() / ".cache/uv/archive-v0")
cached = {re.sub(r"[-_.]+", "-", p.name.removesuffix(".dist-info")).lower()
          for p in cache.glob("*/*.dist-info")}
dest = root / "wheels"
dest.mkdir(exist_ok=True)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

for package in lock["packages"]:
    key = re.sub(r"[-_.]+", "-", package["name"] + "-" + package["version"]).lower()
    if key in cached:
        continue
    wheel = package["wheels"][0]
    url = wheel["url"]
    expected = wheel["hashes"]["sha256"]
    target = dest / urllib.parse.unquote(url.rsplit("/", 1)[1])
    if target.exists() and sha(target) == expected:
        continue
    if os.name == "nt":
        if package["name"] == "torch":
            url = "https://mirrors.aliyun.com/pytorch-wheels/cu128/" + urllib.parse.quote(target.name)
        else:
            index = "https://mirrors.aliyun.com/pypi/simple/" + package["name"] + "/"
            with urllib.request.urlopen(index, timeout=60) as response:
                body = response.read().decode()
            links = re.findall(r'href=[\"\x27]([^\"\x27]+)', body)
            match = next((html.unescape(link) for link in links
                          if urllib.parse.unquote(html.unescape(link).split("#")[0].rsplit("/", 1)[-1]) == target.name), None)
            if match is None:
                raise RuntimeError("Locked wheel missing from mirror: " + target.name)
            url = urllib.parse.urljoin(index, match).split("#")[0]
    print("Downloading", target.name, flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=60) as response:
        if response.status != 206:
            raise RuntimeError("Server did not honor Range")
        total = int(response.headers["Content-Range"].rsplit("/", 1)[1])
    parts = dest / (target.name + ".parts")
    parts.mkdir(exist_ok=True)
    chunk = 2 * 1024**2
    def fetch(start):
        end = min(start + chunk, total) - 1
        part = parts / str(start)
        size = end - start + 1
        if part.exists() and part.stat().st_size == size:
            return
        for attempt in range(6):
            try:
                request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{total}":
                        raise RuntimeError("Unexpected Content-Range")
                    data = response.read()
                if len(data) != size:
                    raise RuntimeError("Truncated response")
                part.write_bytes(data)
                return
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(min(attempt + 1, 5))
    starts = list(range(0, total, chunk))
    with ThreadPoolExecutor(max_workers=12) as pool:
        for index, _ in enumerate(pool.map(fetch, starts), 1):
            if index % 50 == 0 or index == len(starts):
                print(f"  {index}/{len(starts)} chunks", flush=True)
    with target.open("wb") as stream:
        for start in starts:
            stream.write((parts / str(start)).read_bytes())
    if sha(target) != expected:
        raise RuntimeError("Wheel SHA256 mismatch: " + target.name)
    print("Verified", target.name, flush=True)
print("All missing locked wheels downloaded", flush=True)
