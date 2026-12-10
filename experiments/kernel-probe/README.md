# Qwen3.5 Windows kernel probe

2026-12-05 throwaway probe. This directory is isolated from `.venv-train27`; no training checkpoint or frozen run configuration is changed.

## Installed only in `site/`

- `flash-linear-attention==0.6.1`
- `fla-core==0.6.1`
- `triton-windows==3.9.0.post30` (`triton.__version__` reports 3.9.0)

The original environment still has no `fla` or `causal_conv1d`, and retains `triton-windows==3.6.0.post26`.

`causal-conv1d==1.7.0` is not installed: PyPI and the official GitHub v1.7.0 release provide no matching Windows / CPython 3.11 / Torch 2.11 binary. This machine currently has no NVCC or MSVC build toolchain. Unofficial older Windows wheels were not used because their Torch/ABI compatibility is unknown. The causal depthwise convolution can remain on the PyTorch fallback while FLA is tested independently.

## Evidence

- `probe_fla.py`: FLA forward and backward completed; output, final state, and five input gradients were finite. The same seeded inputs were compared with the unwrapped Transformers PyTorch reference at `[B=1,T=65,H=4,D=64]`.
- Output max absolute difference: `0.00048828125`; mean absolute difference: `0.0000244673`.
- Final-state max absolute difference: `0.0042408705`; mean absolute difference: `0.0001719826`.
- `benchmark_fla.py`: at `[B=1,T=256,H=32,D=128]`, reference forward+backward took `1.2723485 s`; FLA's first call took `189.8298631 s` (autotune/initialization), then three same-process calls took `0.0026494`, `0.0017954`, and `0.0025470 s`.
- The speed ratio is an operator-only observation under other GPU load, not an end-to-end training estimate.
- Transformers 5.17.0 binds `chunk_gated_delta_rule` to `fla.ops.gated_delta_rule.chunk` when this `site/` directory is on `PYTHONPATH`.
- Latest real checkpoint remains `step-00007158-40fbbbb3`; all six recorded SHA-256 hashes matched after the probe.

## Reproduce the probe

```powershell
$env:PYTHONPATH = (Resolve-Path experiments/kernel-probe/site).Path
$env:TRITON_DEFAULT_FP_FUSION = '1'
.\.venv-train27\Scripts\python.exe -u experiments/kernel-probe/probe_fla.py
.\.venv-train27\Scripts\python.exe -u experiments/kernel-probe/benchmark_fla.py
```

## FlashAttention / SDPA probe

`flash-attn==2.8.3.post2` has no matching Windows / CPython 3.11 binary wheel, so it was not installed. `probe_sdpa.py` exercised Qwen-shaped BF16 GQA inputs (`Q heads=16`, `KV heads=4`, `head_dim=256`). Explicit FLASH, EFFICIENT, and CUDNN SDPA backends all failed. PyTorch reported that this Windows build was not compiled with FlashAttention; the efficient backend also rejects head dimensions above 128. Consequently, changing the Transformers attention string alone cannot enable FlashAttention in the current environment.

## Torch 2.10 + HF kernels route (blocked upstream, workaround verified)

Separate environment `.venv-kernels-probe` (`torch 2.10.0+cu128`, `kernels 0.16.2`, `transformers 5.17.0`):

- Transformers 5.17.0 requires `0.16.0 <= kernels < 0.17.0`.
- `kernels` resolves variants from the **kernel**-type Hub repo, which ships 24 variants and **none for Windows**. Windows builds (`torch210-cu128-x86_64-windows`, `torch210-cu130-x86_64-windows`) exist only in the legacy **model**-type repo (44 variants).
- `get_kernel('kernels-community/flash-attn2', ...)` therefore fails with `FileNotFoundError` listing only Linux candidates, at `version=3`, `version=4`, and `revision=main`.
- Workaround: `install_hf_windows_shim.py` repackages the downloaded model-repo Windows variant into a `flash_attn` package (hard links, plus `flash_attn-2.8.3.dist-info`). After that `is_flash_attn_2_available()` returns `True`.

Verification at `head_dim=256`, GQA `16/4`, BF16, causal, backward:

| Probe | Result |
| --- | --- |
| `probe_hf_windows_fa2.py` raw kernel `[B=2,T=512]` | finite; output max diff `0.0078125`; gradients `1.5e-8 ~ 6e-8`; steady `1.5–2.9 ms` |
| `probe_qwen_fa2.py` unpadded layer | output max diff `0.00195`; input grad `7.45e-9` |
| `probe_qwen_fa2.py` right-padded (varlen) layer | output max diff `0.00195`; input grad `2.14e-7` |

## Measured benefit: only at larger batch x seq

`bench_qwen_fa2_events.py`, CUDA events, 20 repeats, single Qwen3.5 full-attention layer with backward:

| Shape | No padding | Right padding |
| --- | --- | --- |
| `B=2, T=192` | FA2 `0.56x` (slower) | FA2 `0.78x` (slower) |
| `B=4, T=512` | FA2 `1.40x` | FA2 `1.28x` |

FlashAttention therefore does not help the current micro-batch-1 configuration, where `T` averages about 222. It becomes positive only after batching. Only 8 of 32 layers are full-attention, so whole-model gains are far below the per-layer ratio. Timings were taken on a shared GPU; absolute values fluctuate, the table is a same-process comparison.

## Not yet established

No 4B end-to-end A/B run has been performed. Do not resume the real run with FLA yet. First release GPU memory, copy the resumable run to a separate probe run, then compare several steps from the same checkpoint for loss, gradient norms, throughput, memory, and checkpoint reload. Only after those checks should a design for using the isolated packages in continued training be considered. The proposed implementation and acceptance gates are in `docs/superpowers/specs/2026-12-05-training-acceleration-design.md`.
