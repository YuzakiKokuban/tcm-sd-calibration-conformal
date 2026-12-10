"""Exploratory local inference on explicitly synthetic cases, not a benchmark."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import traceback

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SYSTEM = """你参与中医证候识别程序的合成数据测试，输入全部为虚构案例。
仅根据输入给出证候候选和简短依据，不提供处方或治疗建议。
不得补造病程、舌象、脉象或其他体征。信息不足或互相矛盾时明确指出，必要时不下结论。
只输出一个JSON对象，字段为：syndrome_candidates（字符串数组，最多3项），
evidence（字符串数组），missing_information（字符串数组），
insufficient_information（布尔值），brief_explanation（字符串）。"""

def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--local-model", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    args = parser.parse_args()
    if args.model not in {"Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B"}:
        parser.error("Current scope: Qwen3.5-2B and Qwen3.5-4B; models below 2B are excluded")
    import torch
    import transformers
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    here = Path(__file__).resolve().parent
    cases_path = here / "cases.jsonl"
    cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not cases or any(case.get("is_synthetic") is not True for case in cases):
        raise ValueError("Only explicitly synthetic cases are allowed")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = here.parents[1] / "runs" / f"smoke-{args.model.split('/')[-1]}-{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    print("Run directory:", out, flush=True)
    config = {**vars(args), "local_model": str(args.local_model) if args.local_model else None, "system_prompt": SYSTEM, "synthetic_only": True,
              "purpose": "Exploratory smoke test; no clinical or research performance claims",
              "dtype": "bfloat16", "do_sample": False, "enable_thinking": False,
              "input_sha256": hashlib.sha256(cases_path.read_bytes()).hexdigest()}
    dump(out / "config.json", config)
    dump(out / "cases.json", cases)
    environment = {"python": platform.python_version(), "platform": platform.platform(),
                   "torch": torch.__version__, "transformers": transformers.__version__,
                   "cuda_runtime": torch.version.cuda,
                   "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}}
    try:
        environment["nvidia_smi"] = subprocess.check_output(["nvidia-smi"], text=True)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; no silent CPU fallback")
        environment["gpu"] = torch.cuda.get_device_name()
        dump(out / "environment.json", environment)
        torch.manual_seed(42)
        if args.local_model:
            manifest = json.loads((args.local_model / "snapshot_manifest.json").read_text(encoding="utf-8"))
            if manifest["model_id"] != args.model:
                raise ValueError("Local snapshot model identity mismatch")
            revision = manifest["revision"]
            license_name = manifest["license"]
            folder = str(args.local_model)
            dump(out / "snapshot_manifest.json", manifest)
        else:
            info = HfApi(token=False).model_info(args.model, revision=args.revision)
            revision = info.sha
            license_name = (info.card_data or {}).get("license", "unknown")
            print("Downloading pinned revision:", revision, flush=True)
            folder = snapshot_download(args.model, revision=revision, token=False, max_workers=2,
                allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "README.md", "LICENSE*"])
        dump(out / "model_metadata.json", {"model_id": args.model, "revision": revision,
             "license": license_name,
             "verification_status": "metadata_checked"})
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        if "Qwen3.5" in args.model:
            from transformers import Qwen3_5ForConditionalGeneration
            model_class = Qwen3_5ForConditionalGeneration
        else:
            model_class = AutoModelForCausalLM
        print("Loading on CUDA", flush=True)
        start = time.perf_counter()
        model = model_class.from_pretrained(folder, dtype=torch.bfloat16,
            device_map={"": "cuda:0"}, local_files_only=True, trust_remote_code=False,
            attn_implementation="sdpa").eval()
        torch.cuda.synchronize()
        load_s = time.perf_counter() - start
        rows = []
        with (out / "outputs.jsonl").open("w", encoding="utf-8") as stream:
            for case in cases:
                messages = [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": "合成病例：" + case["text"]}]
                prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                    add_generation_prompt=True, enable_thinking=False)
                inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.inference_mode():
                    generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                        do_sample=False, pad_token_id=tokenizer.eos_token_id)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                tokens = generated[0, inputs["input_ids"].shape[-1]:]
                raw = tokenizer.decode(tokens, skip_special_tokens=True)
                try:
                    parsed = json.loads(raw)
                    valid = (isinstance(parsed, dict)
                        and isinstance(parsed.get("syndrome_candidates"), list)
                        and len(parsed["syndrome_candidates"]) <= 3
                        and all(isinstance(x, str) for x in parsed["syndrome_candidates"])
                        and all(isinstance(parsed.get(k), list) and all(isinstance(x, str) for x in parsed[k])
                                for k in ("evidence", "missing_information"))
                        and isinstance(parsed.get("insufficient_information"), bool)
                        and isinstance(parsed.get("brief_explanation"), str))
                except (ValueError, TypeError):
                    parsed, valid = None, False
                eos = model.generation_config.eos_token_id
                eos_ids = eos if isinstance(eos, list) else [eos]
                row = {"case_id": case["case_id"], "model_id": args.model, "revision": revision,
                       "raw_output": raw, "parsed_output": parsed, "format_valid": valid,
                       "latency_seconds": elapsed, "generated_tokens": len(tokens),
                       "tokens_per_second": len(tokens) / elapsed,
                       "hit_token_limit": len(tokens) >= args.max_new_tokens and int(tokens[-1]) not in eos_ids,
                       "peak_torch_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                       "peak_torch_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                rows.append(row)
                print(case["case_id"], f"{elapsed:.2f}s", "format_valid=", valid, flush=True)
                print(raw, flush=True)
        dump(out / "summary.json", {"model_id": args.model, "revision": revision,
             "verification_status": "load_tested", "load_seconds": load_s,
             "case_count": len(rows), "format_valid_count": sum(row["format_valid"] for row in rows),
             "max_peak_torch_allocated_mib": max(row["peak_torch_allocated_mib"] for row in rows),
             "note": "Unwarmed serial synthetic inference; speed is not a controlled benchmark. No gold labels or clinical accuracy measurement."})
        print("Completed:", out, flush=True)
    except Exception:
        dump(out / "environment.json", environment)
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise

if __name__ == "__main__":
    main()
