"""Assemble the HF-built Windows FlashAttention-2 variant into a `flash_attn` package.

Why this exists: `kernels` resolves variants from the *kernel*-type Hub repo, which
publishes only Linux/XPU builds for kernels-community/flash-attn2. The Windows
builds exist only in the legacy *model*-type repo, so `kernels.get_kernel(...)`
cannot find them on Windows. This script turns the downloaded variant directory
into a normal `flash_attn` package that Transformers imports natively.

Usage:
    python experiments/kernel-probe/install_hf_windows_shim.py --site-packages <path>
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

VARIANT_RELATIVE = Path("build/torch210-cu128-x86_64-windows")
DEFAULT_VARIANT_ROOT = Path(r"F:\TCM-SD\.cache\kernels-probe\fa2-windows-variant")
VERSION = "2.8.3"
COPY_FILES = (
    "__init__.py",
    "_ops.py",
    "flash_attn_interface.py",
    "bert_padding.py",
    "_flash_attn2_d6b301e.pyd",
    "_flash_attn2_d6b301e.lib",
    "_flash_attn2_d6b301e.exp",
)


def link_or_copy(source: Path, target: Path) -> str:
    if target.exists():
        target.unlink()
    try:
        os.link(source, target)
        return "hardlink"
    except OSError:
        shutil.copy2(source, target)
        return "copy"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--site-packages", required=True, type=Path)
    parser.add_argument("--variant-root", default=DEFAULT_VARIANT_ROOT, type=Path)
    args = parser.parse_args()

    variant = args.variant_root / VARIANT_RELATIVE
    if not variant.is_dir():
        print(f"Missing variant directory: {variant}", file=sys.stderr)
        return 1

    package = args.site_packages / "flash_attn"
    package.mkdir(parents=True, exist_ok=True)
    modes = {name: link_or_copy(variant / name, package / name) for name in COPY_FILES}

    dist_info = args.site_packages / f"flash_attn-{VERSION}.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\n"
        "Name: flash-attn\n"
        f"Version: {VERSION}\n"
        "Summary: FlashAttention-2 (HF kernels Windows build, repackaged locally)\n"
        "Requires-Dist: torch\n"
        "Requires-Dist: einops\n",
        encoding="utf-8",
    )
    (dist_info / "INSTALLER").write_text("local-shim\n", encoding="utf-8")
    (dist_info / "top_level.txt").write_text("flash_attn\n", encoding="utf-8")
    (dist_info / "RECORD").write_text("", encoding="utf-8")

    manifest = {
        "source_variant": str(variant),
        "package": str(package),
        "version": VERSION,
        "file_modes": modes,
    }
    (package / "SHIM_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
