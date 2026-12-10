"""Fetch official Qwen snapshots through a user-authorized mirror and verify files."""
import argparse
import fnmatch
import hashlib
import json
import time
from pathlib import Path
import urllib.parse
import urllib.request

from bootstrap_windows import download

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=["Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B", "Qwen3.8-27B", "Qwen3.8-27B-unsloth-bnb-4bit"])
args = parser.parse_args()
model_id = ("unsloth/" if args.model.endswith("-unsloth-bnb-4bit") else "Qwen/") + args.model
metadata_url = "https://huggingface.co/api/models/" + model_id + "?blobs=true"
out = Path(__file__).resolve().parents[2] / "models" / args.model
out.mkdir(parents=True, exist_ok=True)
metadata_path = out / "official_metadata.json"
if metadata_path.exists():
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
else:
    with urllib.request.urlopen(metadata_url, timeout=60) as response:
        metadata = json.load(response)
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
revision = metadata["sha"]
records = []
for file in metadata["siblings"]:
    name = file["rfilename"]
    if "/" in name or not any(fnmatch.fnmatch(name, p) for p in ["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "README.md", "LICENSE*"]):
        continue
    url = "https://hf-mirror.com/" + model_id + "/resolve/" + revision + "/" + urllib.parse.quote(name)
    target = out / name
    print("Fetching", model_id, name, flush=True)
    if file.get("lfs"):
        url = "https://modelscope.cn/models/" + model_id + "/resolve/master/" + urllib.parse.quote(name)
        expected = file["lfs"]["sha256"]
        download(url, target, expected)
        records.append({"name": name, "sha256": expected, "url": url})
    else:
        expected = file["blobId"]
        def valid(data):
            return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == expected
        if not target.exists() or not valid(target.read_bytes()):
            sources = ["https://modelscope.cn/models/" + model_id + "/resolve/master/" + urllib.parse.quote(name),
                       url, "https://huggingface.co/" + model_id + "/resolve/" + revision + "/" + urllib.parse.quote(name)]
            last_error = None
            for attempt in range(9):
                try:
                    source = sources[attempt % len(sources)]
                    with urllib.request.urlopen(source, timeout=60) as response:
                        data = response.read()
                    if not valid(data):
                        raise RuntimeError("Official Git blob hash mismatch: " + name)
                    target.write_bytes(data)
                    url = source
                    break
                except Exception as error:
                    last_error = error
                    time.sleep(min(attempt + 1, 4))
            else:
                raise last_error
        records.append({"name": name, "git_blob_sha1": expected, "url": url})
manifest = {"model_id": model_id, "revision": revision, "official_metadata_url": metadata_url,
            "license": metadata.get("cardData", {}).get("license", "unknown"),
            "download_endpoint": "HF-Mirror for small files; ModelScope for LFS files, verified against official HF hashes", "files": records}
(out / "snapshot_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
print("Verified snapshot:", out, flush=True)
