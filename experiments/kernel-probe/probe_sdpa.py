"""Throwaway probe for the SDPA backend used at Qwen3.5 attention shapes."""
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def main():
    q = torch.randn(1, 16, 256, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 4, 256, 256, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    print("flash_enabled", torch.backends.cuda.flash_sdp_enabled())
    print("efficient_enabled", torch.backends.cuda.mem_efficient_sdp_enabled())
    print("cudnn_enabled", torch.backends.cuda.cudnn_sdp_enabled())
    for name, backend in [
        ("FLASH", SDPBackend.FLASH_ATTENTION),
        ("EFFICIENT", SDPBackend.EFFICIENT_ATTENTION),
        ("CUDNN", SDPBackend.CUDNN_ATTENTION),
    ]:
        try:
            with sdpa_kernel(backend):
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                torch.cuda.synchronize()
                print(name, "OK", tuple(out.shape), out.dtype, bool(torch.isfinite(out).all()))
        except Exception as error:
            print(name, "FAIL", type(error).__name__, str(error)[:500])


if __name__ == "__main__":
    main()
