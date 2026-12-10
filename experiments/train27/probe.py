"""Bounded synthetic QLoRA training probe; never a clinical experiment."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import threading
import time
import traceback

for key, value in {"HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1",
    "UNSLOTH_DISABLE_STATISTICS": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "TOKENIZERS_PARALLELISM": "false", "WANDB_MODE": "disabled",
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}.items():
    os.environ.setdefault(key, value)

def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/Qwen3.8-27B-unsloth-bnb-4bit"))
    parser.add_argument("--steps", type=int, choices=[1, 2], default=2)
    parser.add_argument("--sequence-length", type=int, choices=[128, 256], default=128)
    parser.add_argument("--gpu-budget-gib", type=float, default=14.0)
    parser.add_argument("--reserve-gib", type=float, default=2.0)
    parser.add_argument("--max-seconds", type=int, default=900)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    model_dir = args.model.resolve()
    manifest = json.loads((model_dir / "snapshot_manifest.json").read_text(encoding="utf-8"))
    if manifest["model_id"] != "unsloth/Qwen3.8-27B-unsloth-bnb-4bit":
        raise ValueError("Only the reviewed 27B training snapshot is allowed")
    out = root / "runs" / ("train27-probe-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ"))
    out.mkdir(parents=True, exist_ok=False)
    state = {"status": "running", "phase": "imports", "synthetic_only": True,
             "model_id": manifest["model_id"], "revision": manifest["revision"]}
    dump(out / "status.json", state)
    dump(out / "config.json", {**vars(args), "model": str(model_dir), "rank": 4,
        "target_modules": ["q_proj", "v_proj"], "batch_size": 1, "seed": 42,
        "purpose": "Minimal training mechanics only; not scientific performance or a production recipe"})
    dump(out / "snapshot_manifest.json", manifest)
    print("Probe directory:", out, flush=True)
    started = time.monotonic()
    finished = threading.Event()
    import psutil
    def watch():
        low = 0
        while not finished.wait(5):
            available = psutil.virtual_memory().available
            low = low + 1 if available < 768 * 1024**2 else 0
            reason = "low_system_memory" if low >= 3 else "runtime_limit" if time.monotonic() - started > args.max_seconds else None
            if reason:
                state.update(status="aborted", reason=reason, available_ram_mib=available / 2**20)
                dump(out / "status.json", state)
                print("Probe stopped:", reason, flush=True)
                os._exit(72)
    threading.Thread(target=watch, daemon=True).start()
    try:
        from unsloth import FastModel
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        total = torch.cuda.get_device_properties(0).total_memory
        if not 0 < args.gpu_budget_gib * 2**30 <= total:
            raise ValueError("Invalid GPU budget")
        torch.cuda.set_per_process_memory_fraction(args.gpu_budget_gib * 2**30 / total)
        torch.manual_seed(42)
        dump(out / "environment.json", {"python": os.sys.version, "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}})
        def phase(name, **details):
            state.update(phase=name, **details)
            dump(out / "status.json", state)
            print("Phase:", name, details, flush=True)
        phase("load", available_ram_gib=round(psutil.virtual_memory().available / 2**30, 2))
        model, processor = FastModel.from_pretrained(
            model_name=str(model_dir), max_seq_length=args.sequence_length,
            dtype=torch.bfloat16, load_in_4bit=True, full_finetuning=False,
            use_exact_model_name=True, trust_remote_code=False, local_files_only=True,
            device_map="sequential", offload_layers="auto", offload_embedding=True,
            device_map_planner_kwargs={"reserve_bytes": int(args.reserve_gib * 2**30), "prefetch_depth": 1,
                                       "lora_rank": 4, "batch_size": 1})
        phase("attach_adapters")
        model = FastModel.get_peft_model(model, r=4, lora_alpha=8, lora_dropout=0,
            target_modules=["q_proj", "v_proj"], bias="none",
            finetune_vision_layers=False, finetune_language_layers=True,
            finetune_attention_modules=True, finetune_mlp_modules=False,
            use_gradient_checkpointing="unsloth", random_state=42,
            offload_layers="auto", prefetch_depth=1)
        swapper = getattr(model, "_unsloth_block_swap", None)
        state["offloaded_layers"] = list(getattr(swapper, "indices", []))
        if not state["offloaded_layers"]:
            raise RuntimeError("Training layer offload was not installed")
        dump(out / "status.json", state)
        if hasattr(FastModel, "for_training"):
            FastModel.for_training(model)
        model.train()
        model.config.use_cache = False
        if hasattr(model.config, "text_config"):
            model.config.text_config.use_cache = False
        tokenizer = getattr(processor, "tokenizer", processor)
        trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        if not trainable or any("lora_" not in name for name, _ in trainable):
            raise RuntimeError("Expected only LoRA parameters to be trainable")
        before = {name: p.detach().float().cpu().clone() for name, p in trainable}
        optimizer = torch.optim.AdamW([p for _, p in trainable], lr=1e-4)
        cases = [
            {"is_synthetic": True, "text": "食少，便溏，乏力，舌淡，脉弱。", "target": "脾气虚证"},
            {"is_synthetic": True, "text": "胸胁胀痛，善太息，症状随情绪变化，脉弦。", "target": "肝气郁结证"}]
        dump(out / "synthetic_examples.json", cases)
        measurements = []
        for index in range(args.steps):
            case = cases[index]
            messages = [{"role": "system", "content": "合成训练测试，只输出证候标签。"},
                        {"role": "user", "content": case["text"]}]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            full = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": case["target"]}],
                        tokenize=False, add_generation_prompt=False, enable_thinking=False)
            prefix_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            inputs = tokenizer(full, add_special_tokens=False, return_tensors="pt")
            if inputs["input_ids"].shape[1] > args.sequence_length:
                raise RuntimeError("Synthetic example exceeds bounded sequence length")
            if inputs["input_ids"][0, :len(prefix_ids)].tolist() != prefix_ids:
                raise RuntimeError("Chat template prefix mismatch; refusing incorrect loss mask")
            inputs = {key: value.to("cuda:0") for key, value in inputs.items()}
            labels = inputs["input_ids"].clone()
            labels[:, :len(prefix_ids)] = -100
            if not (labels != -100).any():
                raise RuntimeError("No supervised tokens")
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            phase("forward", step=index + 1)
            loss = model(**inputs, labels=labels).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            phase("backward", step=index + 1, loss=float(loss.detach()))
            loss.backward()
            gradients = [p.grad for _, p in trainable if p.grad is not None]
            if not gradients or any(not torch.isfinite(g).all() for g in gradients):
                raise RuntimeError("Missing or non-finite gradients")
            grad_norm = sum(float(g.detach().float().norm()) for g in gradients)
            if grad_norm == 0:
                raise RuntimeError("Zero adapter gradients")
            phase("optimizer", step=index + 1)
            optimizer.step()
            torch.cuda.synchronize()
            measurements.append({"step": index + 1, "loss": float(loss.detach()),
                "gradient_norm_sum": grad_norm, "seconds": time.perf_counter() - start,
                "tokens": inputs["input_ids"].shape[1],
                "peak_torch_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "peak_torch_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                "available_ram_gib": psutil.virtual_memory().available / 2**30,
                "process_rss_gib": psutil.Process().memory_info().rss / 2**30})
            dump(out / "steps.json", measurements)
        changed = sum(not torch.equal(before[name], p.detach().float().cpu()) for name, p in trainable)
        if changed == 0:
            raise RuntimeError("Optimizer did not change adapter weights")
        phase("save_adapter", changed_tensors=changed)
        model.save_pretrained(out / "adapter", safe_serialization=True)
        hashes = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (out / "adapter").glob("*") if p.is_file()}
        state.update(status="passed", phase="complete", completed_steps=len(measurements),
            trainable_parameters=sum(p.numel() for _, p in trainable), changed_tensors=changed,
            adapter_file_sha256=hashes,
            limitation="Only short synthetic text, batch 1, rank 4, q/v adapters; no clinical efficacy or long-run stability validation")
        dump(out / "status.json", state)
        print("Training probe passed:", out, flush=True)
    except Exception as error:
        state.update(status="failed", error_type=type(error).__name__, error=str(error))
        dump(out / "status.json", state)
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        finished.set()

if __name__ == "__main__":
    main()
