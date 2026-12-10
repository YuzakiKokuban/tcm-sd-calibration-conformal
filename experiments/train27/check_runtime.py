"""Check native Windows import and NF4 forward/backward before loading 27B."""
import os
import faulthandler
faulthandler.enable()
faulthandler.dump_traceback_later(30)
for key in ["UNSLOTH_DISABLE_STATISTICS", "HF_HUB_DISABLE_TELEMETRY", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"]:
    os.environ[key] = "1"
os.environ["DO_NOT_TRACK"] = "1"
print("Importing Unsloth", flush=True)
from unsloth import FastModel
import torch
import bitsandbytes as bnb
import triton
import transformers
print("Versions", torch.__version__, transformers.__version__, bnb.__version__, triton.__version__, flush=True)
print("GPU", torch.cuda.get_device_name(), flush=True)
layer = bnb.nn.Linear4bit(128, 128, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4").cuda()
value = torch.randn(2, 128, dtype=torch.bfloat16, device="cuda", requires_grad=True)
layer(value).float().square().mean().backward()
torch.cuda.synchronize()
assert value.grad is not None and torch.isfinite(value.grad).all() and value.grad.abs().sum() > 0
print("NF4 CUDA forward and input backward passed", flush=True)
faulthandler.cancel_dump_traceback_later()
