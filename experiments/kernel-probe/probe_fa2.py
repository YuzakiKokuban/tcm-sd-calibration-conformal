"""Throwaway FlashAttention-2 probe at Qwen3.5 full-attention shapes."""
import json
import time

import torch
import torch.nn.functional as F
from flash_attn import flash_attn_func
from torch.nn.attention import SDPBackend, sdpa_kernel


def make_inputs(seed=42, batch=2, length=512, heads=16, kv_heads=4, width=256):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(batch, length, heads, width, device="cuda", dtype=torch.bfloat16, generator=generator)
    k = torch.randn(batch, length, kv_heads, width, device="cuda", dtype=torch.bfloat16, generator=generator)
    v = torch.randn(batch, length, kv_heads, width, device="cuda", dtype=torch.bfloat16, generator=generator)
    return q, k, v


def run_flash(values):
    variables = tuple(x.detach().clone().requires_grad_(True) for x in values)
    start = time.perf_counter()
    output = flash_attn_func(*variables, dropout_p=0.0, causal=True)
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
    values = make_inputs()
    reference, reference_grads, reference_seconds = run_reference(values)
    flash, flash_grads, flash_seconds = run_flash(values)
    steady = [run_flash(values)[2] for _ in range(3)]
    print(json.dumps({
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "capability": torch.cuda.get_device_capability(0),
        "flash_attn": __import__("flash_attn").__version__,
        "shape": [list(x.shape) for x in values],
        "dtype": str(values[0].dtype),
        "causal": True,
        "gqa": True,
        "head_dim": values[0].shape[-1],
        "flash_finite": all(bool(torch.isfinite(x).all()) for x in (flash, *flash_grads)),
        "reference_finite": all(bool(torch.isfinite(x).all()) for x in (reference, *reference_grads)),
        "output_difference": difference(flash, reference),
        "gradient_differences": [difference(a, b) for a, b in zip(flash_grads, reference_grads)],
        "reference_seconds": reference_seconds,
        "flash_first_seconds": flash_seconds,
        "flash_steady_seconds": steady,
    }, indent=2))


if __name__ == "__main__":
    main()
