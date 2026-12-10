"""Throwaway integration probe: Qwen3.5 full-attention layer with FA2 vs SDPA.

Covers both the unpadded path and the right-padded path that training uses
(the latter exercises Transformers' varlen/unpad branch for FlashAttention).
GQA matches the real model: 16 query heads, 4 KV heads, head_dim 256.
"""
import json
import time

import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention

HEAD_DIM = 256
NUM_HEADS = 16
NUM_KV_HEADS = 4
HIDDEN = NUM_HEADS * HEAD_DIM  # 4096 keeps the probe self-consistent
ROPE_DIM = 64


def config(attn_implementation):
    return Qwen3_5TextConfig(
        hidden_size=HIDDEN,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        attention_bias=False,
        attention_dropout=0.0,
        rms_norm_eps=1e-6,
        attn_implementation=attn_implementation,
    )


def make_batch(batch=2, length=192, lengths=None):
    torch.manual_seed(7)
    lengths = lengths or [length, length // 2]
    hidden = torch.randn(batch, length, HIDDEN, device="cuda", dtype=torch.bfloat16)
    cos = torch.randn(batch, length, ROPE_DIM, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(batch, length, ROPE_DIM, device="cuda", dtype=torch.bfloat16)
    mask = torch.zeros(batch, length, device="cuda", dtype=torch.long)
    for row, valid in enumerate(lengths):
        mask[row, :valid] = 1
    return hidden, cos, sin, mask


def sdpa_mask_from(valid_mask):
    """4D bool mask (True = attend) combining causality with right padding."""
    batch, length = valid_mask.shape
    causal = torch.ones(length, length, device=valid_mask.device, dtype=torch.bool).tril()
    keep = causal.view(1, 1, length, length) & valid_mask.bool().view(batch, 1, 1, length)
    return keep


def run(layer, hidden, cos, sin, mask):
    variables = hidden.detach().clone().requires_grad_(True)
    start = time.perf_counter()
    output, _ = layer(variables, position_embeddings=(cos, sin), attention_mask=mask)
    output.float().square().mean().backward()
    torch.cuda.synchronize()
    return output.detach(), variables.grad.detach(), time.perf_counter() - start


def difference(left, right):
    a, b = left.float(), right.float()
    return {
        "max_abs": (a - b).abs().max().item(),
        "mean_abs": (a - b).abs().mean().item(),
        "reference_rms": b.square().mean().sqrt().item(),
    }


def scenario(name, mask_mode):
    flash = Qwen3_5Attention(config("flash_attention_2"), layer_idx=3).cuda().bfloat16()
    reference = Qwen3_5Attention(config("sdpa"), layer_idx=3).cuda().bfloat16()
    reference.load_state_dict(flash.state_dict())
    flash.train()
    reference.train()

    hidden, cos, sin, valid_mask = make_batch()
    padded = mask_mode != "none"
    # Each implementation receives the mask format the model itself would build.
    fa2_mask = valid_mask if padded else None
    ref_mask = sdpa_mask_from(valid_mask) if padded else None
    ref_out, ref_grad, ref_seconds = run(reference, hidden, cos, sin, ref_mask)
    flash_out, flash_grad, flash_seconds = run(flash, hidden, cos, sin, fa2_mask)

    keep = valid_mask.bool()
    return {
        "scenario": name,
        "padded": padded,
        "flash_finite": bool(torch.isfinite(flash_out).all() and torch.isfinite(flash_grad).all()),
        "reference_finite": bool(torch.isfinite(ref_out).all() and torch.isfinite(ref_grad).all()),
        # Padded tail rows are undefined for the unpad path, so score valid tokens only.
        "output_difference_valid_tokens": difference(flash_out[keep], ref_out[keep]),
        "input_gradient_difference_valid_tokens": difference(flash_grad[keep], ref_grad[keep]),
        "reference_seconds": ref_seconds,
        "flash_seconds": flash_seconds,
    }


def main():
    results = [scenario("unpadded", "none"), scenario("right_padded", "mask")]
    print(json.dumps({
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "capability": torch.cuda.get_device_capability(0),
        "head_dim": HEAD_DIM,
        "num_heads": NUM_HEADS,
        "num_kv_heads": NUM_KV_HEADS,
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
