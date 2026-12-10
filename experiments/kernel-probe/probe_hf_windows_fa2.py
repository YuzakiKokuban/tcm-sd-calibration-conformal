"""Throwaway probe: load the HF-built Windows FA2 variant directly and compare with SDPA.

Bypasses the `kernels` resolver because the kernel-type repo does not publish
Windows variants (only the legacy model-type repo does).
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

VARIANT = Path(r"F:\TCM-SD\.cache\kernels-probe\fa2-windows-variant\build\torch210-cu128-x86_64-windows")


def load_module():
    """Import the variant as a package, mirroring kernels.utils._import_from_path."""
    file_path = VARIANT / "__init__.py"
    spec = importlib.util.spec_from_file_location("flash_attn_hf_variant", file_path)
    if spec is None:
        raise ImportError(f"No spec for {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["flash_attn_hf_variant"] = module
    spec.loader.exec_module(module)
    return module


def make_inputs(seed=42, batch=2, length=512, heads=16, kv_heads=4, width=256):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(batch, length, heads, width, device="cuda", dtype=torch.bfloat16, generator=generator)
    k = torch.randn(batch, length, kv_heads, width, device="cuda", dtype=torch.bfloat16, generator=generator)
    v = torch.randn(batch, length, kv_heads, width, device="cuda", dtype=torch.bfloat16, generator=generator)
    return q, k, v


def run_flash(module, values):
    variables = tuple(x.detach().clone().requires_grad_(True) for x in values)
    start = time.perf_counter()
    output = module.flash_attn_func(*variables, causal=True)
    output.float().square().mean().backward()
    torch.cuda.synchronize()
    return output.detach(), tuple(x.grad.detach() for x in variables), time.perf_counter() - start


def run_reference(values):
    variables = tuple(x.detach().clone().requires_grad_(True) for x in values)
    q, k, v = (x.transpose(1, 2) for x in variables)
    start = time.perf_counter()
    with sdpa_kernel(SDPBackend.MATH):
        output = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    output = output.transpose(1, 2).contiguous()
    output.float().square().mean().backward()
    torch.cuda.synchronize()
    return output.detach(), tuple(x.grad.detach() for x in variables), time.perf_counter() - start


def difference(left, right):
    a, b = left.float(), right.float()
    return {
        "max_abs": (a - b).abs().max().item(),
        "mean_abs": (a - b).abs().mean().item(),
        "reference_rms": b.square().mean().sqrt().item(),
    }


def main():
    module = load_module()
    values = make_inputs()
    ref_out, ref_grads, ref_seconds = run_reference(values)
    flash_out, flash_grads, flash_seconds = run_flash(module, values)
    steady = [run_flash(module, values)[2] for _ in range(3)]
    print(json.dumps({
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "capability": torch.cuda.get_device_capability(0),
        "variant": VARIANT.name,
        "shape": [list(x.shape) for x in values],
        "dtype": str(values[0].dtype),
        "gqa": True,
        "causal": True,
        "head_dim": values[0].shape[-1],
        "flash_finite": all(bool(torch.isfinite(x).all()) for x in (flash_out, *flash_grads)),
        "reference_finite": all(bool(torch.isfinite(x).all()) for x in (ref_out, *ref_grads)),
        "output_difference": difference(flash_out, ref_out),
        "gradient_differences": [difference(a, b) for a, b in zip(flash_grads, ref_grads)],
        "reference_seconds": ref_seconds,
        "flash_first_seconds": flash_seconds,
        "flash_steady_seconds": steady,
    }, indent=2))


if __name__ == "__main__":
    main()
