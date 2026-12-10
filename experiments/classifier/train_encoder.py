"""Full-data training, validation, independent dual calibration and bundle sealing for ~100M chunked-pooling bidirectional encoder."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
for k, v in {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
    "WANDB_DISABLED": "true",
    "TOKENIZERS_PARALLELISM": "false",
}.items():
    os.environ[k] = v

from tcm_sd_lab.training.full_support import (
    RunLock,
    atomic_json,
    check_group_gradients,
    epoch_batches,
    file_hash,
    load_checkpoint,
    lr_factor,
    read_json,
    record_launch,
    save_checkpoint,
    trainable_parameter_hash,
)


class StopRequested(Exception):
    pass


def backward_chunked_batch(model, records, micro_batch_size, pad_id, device):
    import torch
    from tcm_sd_lab.models.encoder_classifier import collate_chunked_records

    losses = []
    n = len(records)
    for start in range(0, n, micro_batch_size):
        chunk = records[start : start + micro_batch_size]
        batch = collate_chunked_records(chunk, pad_id, device)
        targets = torch.tensor([row["label"] for row in chunk], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**batch)
        loss = torch.nn.functional.cross_entropy(logits.float(), targets, reduction="none")
        if not torch.isfinite(loss).all():
            raise RuntimeError("Non-finite loss")
        (loss.sum() / n).backward()
        losses.extend(loss.detach().float().cpu().tolist())
        del logits, targets, loss, batch
    return sum(losses) / n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/roberta_wwm_ext_chunked_detection.json")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = read_json(args.config)
    if args.resume and args.run_dir is None:
        parser.error("--resume requires --run-dir")
    out = (
        args.run_dir
        or ROOT / "data/private/full-runs" / ("roberta-wwm-ext-chunked-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ"))
    ).resolve()
    if not out.is_relative_to((ROOT / "data/private/full-runs").resolve()):
        raise ValueError("Use a private full-runs directory")
    if args.resume:
        if not out.is_dir() or read_json(out / "config.json") != cfg:
            raise ValueError("Resume configuration mismatch")
    else:
        out.mkdir(parents=True, exist_ok=False)
        atomic_json(out / "config.json", cfg)

    run_lock = RunLock(out / "worker.lock")
    latest = out / "checkpoints/latest.json"
    record_launch(out, args.resume, read_json(latest)["checkpoint"] if latest.exists() else None)
    if args.resume:
        (out / "stop_requested").unlink(missing_ok=True)
    print("Encoder training run:", out, flush=True)

    done = threading.Event()
    stop = threading.Event()
    stop_reason = ["requested"]
    state = {
        "epoch": 0,
        "next_batch": 0,
        "global_step": 0,
        "samples_seen": 0,
        "best_macro_f1": -1.0,
        "best_nll": None,
        "bad_epochs": 0,
        "best_checkpoint": None,
        "pending_validation": False,
        "early_stopped": False,
    }
    writer = None
    optimizer = None
    scheduler = None
    model = None
    identity = None
    cuda_ready = False
    finalizing = False
    if args.resume and latest.exists():
        name = read_json(latest)["checkpoint"]
        state = read_json(out / "checkpoints" / name / "metadata.json")["state"]

    train_n = cfg["role_limits"]["train"]
    total_steps = math.ceil(train_n / cfg["batch_size"]) * cfg["epochs"]
    warmup_steps = max(1, int(total_steps * cfg.get("warmup_ratio", 0.06)))
    progress = {
        "run": out.name,
        "status": "running",
        "phase": "imports",
        "pid": os.getpid(),
        "total_epochs": cfg["epochs"],
        "train_records": train_n,
        "validation_records": cfg["role_limits"]["validation"],
        "total_steps": total_steps,
        "tensorboard_url": cfg["tensorboard_url"],
        "resumed": args.resume,
    }

    import psutil

    start = time.monotonic()
    ema = None

    def snapshot(**updates):
        progress.update(updates)
        progress.update(
            global_step=state["global_step"],
            epoch=state["samples_seen"] / train_n,
            samples_seen=state["samples_seen"],
            last_update_utc=datetime.now(timezone.utc).isoformat(),
            available_ram_gib=psutil.virtual_memory().available / 2**30,
        )
        if ema is not None:
            progress.update(seconds_per_step_ema=ema, eta_training_seconds=max(0, total_steps - state["global_step"]) * ema)
        if cuda_ready:
            progress.update(
                gpu_allocated_gib=torch.cuda.memory_allocated() / 2**30,
                gpu_peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                gpu_peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            )
        if optimizer:
            progress.update(lr_lora=optimizer.param_groups[0]["lr"], lr_head=optimizer.param_groups[1]["lr"])
        atomic_json(out / "progress.json", progress)

    def phase(name, **values):
        snapshot(phase=name, **values)
        print("Phase:", name, values, flush=True)

    def check_stop():
        if (out / "stop_requested").exists():
            stop_reason[0] = "user_stop"
            stop.set()
        if stop.is_set():
            raise StopRequested(stop_reason[0])

    def watch():
        low = 0
        while not done.wait(5):
            low = low + 1 if psutil.virtual_memory().available < 1024 * 2**20 else 0
            if low >= 3:
                stop_reason[0] = "low_system_ram"
                stop.set()

    threading.Thread(target=watch, daemon=True).start()
    snapshot()

    try:
        import numpy as np
        import torch
        from torch.utils.tensorboard import SummaryWriter
        from transformers import AutoTokenizer
        from tcm_sd_lab.data.classification import load_development, prediction_identity
        from tcm_sd_lab.evaluation.metrics import calibration_metrics, classification, logit_nll, softmax
        from tcm_sd_lab.models.decisions import DecisionPipeline, label_hash
        from tcm_sd_lab.models.encoder_classifier import (
            EncoderClassifier,
            collate_chunked_records,
            encode_chunked_input,
            seal_encoder_bundle,
            verify_encoder_bundle,
        )

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.set_num_threads(4)
        torch.manual_seed(cfg["seed"])
        random.seed(cfg["seed"])
        torch.cuda.set_per_process_memory_fraction(0.90)
        cuda_ready = True
        if os.name == "nt":
            import ctypes

            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

        tb = ROOT / cfg["tensorboard_root"] / out.name
        writer = SummaryWriter(str(tb), purge_step=state["global_step"] + 1 if args.resume else None, flush_secs=5)

        data = cfg["data"]
        source = ROOT / Path(data["split_plan"]).parent
        archive = source / "TCM_SD_train_dev.zip"
        if file_hash(archive) != data["archive_sha256"] or file_hash(ROOT / data["split_plan"]) != data["split_plan_sha256"]:
            raise ValueError("Frozen data version mismatch")

        model_dir = ROOT / cfg["model_path"]
        metadata = read_json(model_dir / "snapshot_manifest.json")
        cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
        pad_id = int(tokenizer.pad_token_id)

        window_size = int(cfg["window_size"])
        window_stride = int(cfg["window_stride"])
        input_fields = cfg.get("input_fields", ["chief_complaint", "description", "detection"])

        cache = out / "prepared.pt"
        cache_manifest = out / "prepared_manifest.json"
        cache_identity = {"config_sha256": cfg_hash, "base_revision": metadata["revision"]}
        if cache.exists() and cache_manifest.exists():
            manifest = read_json(cache_manifest)
            if manifest["identity"] != cache_identity or manifest["sha256"] != file_hash(cache):
                raise ValueError("Prepared cache mismatch")
            prepared = torch.load(cache, map_location="cpu", weights_only=True)
            labels = tuple(prepared["labels"])
            encoded = prepared["encoded"]
            phase("cached_data_loaded", training_records=len(encoded["train"]))
        else:
            phase("prepare_all_training_data")
            limits = {r: cfg["role_limits"][r] for r in ("train", "validation")}
            rows, labels = load_development(
                archive, ROOT / data["split_plan"], data["split_plan_sha256"], limits, cfg["seed"], input_fields=input_fields
            )
            if len(labels) != cfg["n_classes"]:
                raise ValueError("Expected 148 training classes")
            encoded = {}
            for role, records in rows.items():
                encoded[role] = []
                for i, row in enumerate(records, 1):
                    item = encode_chunked_input(tokenizer, row["text"], window_size=window_size, stride=window_stride)
                    item["label"] = row["label"]
                    encoded[role].append(item)
                    if i % 512 == 0:
                        phase("tokenize_" + role, prepared_records=i, preparation_total=len(records))
                        check_stop()
            del rows
            summary = {
                role: {
                    "records": len(recs),
                    "truncated": sum(1 for e in recs if e["truncated"]),
                    "multi_window_records": sum(1 for e in recs if e["n_windows"] > 1),
                    "max_windows": max(e["n_windows"] for e in recs),
                    "mean_windows": sum(e["n_windows"] for e in recs) / len(recs),
                }
                for role, recs in encoded.items()
            }
            atomic_json(
                out / "input_summary.json",
                {
                    "roles": summary,
                    "n_classes": len(labels),
                    "input_fields": input_fields,
                    "window_size": window_size,
                    "window_stride": window_stride,
                    "official_test_read": False,
                },
            )
            torch.save({"labels": list(labels), "encoded": encoded}, out / "prepared.tmp")
            (out / "prepared.tmp").replace(cache)
            atomic_json(cache_manifest, {"identity": cache_identity, "sha256": file_hash(cache)})

        identity = {**cache_identity, "label_sha256": label_hash(labels)}
        atomic_json(out / "identity.json", identity)

        phase("load_classifier", free_cuda_gib=torch.cuda.mem_get_info()[0] / 2**30)
        model = EncoderClassifier.fresh(model_dir, len(labels), device="cuda:0")
        atomic_json(
            out / "initialization.json",
            {
                "seed": cfg["seed"],
                "base_revision": metadata["revision"],
                "trainable_parameters_sha256": trainable_parameter_hash(model),
            },
        )

        encoder_params = list(model.encoder.parameters())
        head_params = list(model.head.parameters())
        optimizer = torch.optim.AdamW(
            [
                {"params": encoder_params, "lr": cfg["lr_encoder"], "weight_decay": cfg.get("weight_decay", 0.01)},
                {"params": head_params, "lr": cfg["lr_head"], "weight_decay": cfg.get("weight_decay", 0.01)},
            ]
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, warmup_steps, total_steps))

        def extra_state():
            return {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "python_rng": random.getstate(),
            }

        def checkpoint(is_best=False):
            name = save_checkpoint(out / "checkpoints", model, extra_state(), state, identity, keep=cfg["keep_checkpoints"], is_best=is_best)
            snapshot(checkpoint=name)
            writer.flush()
            return name

        if args.resume and latest.exists():
            name = read_json(latest)["checkpoint"]
            state, extra = load_checkpoint(out / "checkpoints", name, model, identity)
            optimizer.load_state_dict(extra["optimizer"])
            scheduler.load_state_dict(extra["scheduler"])
            torch.set_rng_state(extra["torch_rng"])
            torch.cuda.set_rng_state_all(extra["cuda_rng"])
            random.setstate(extra["python_rng"])
            phase("resumed", resumed_from=name)

        atomic_json(
            out / "environment.json",
            {
                "python": sys.version,
                "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(),
                "trainable_parameters": sum(p.numel() for p in (*encoder_params, *head_params)),
                "model_revision": metadata["revision"],
            },
        )

        def score(records, role, eval_bs=16):
            model.eval()
            result = []
            phase("score_" + role, scored_records=0, score_total=len(records))
            scored_count = 0
            last_reported = 0
            with torch.inference_mode():
                for start_idx in range(0, len(records), eval_bs):
                    chunk = records[start_idx : start_idx + eval_bs]
                    batch = collate_chunked_records(chunk, pad_id, "cuda:0")
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(**batch)
                    result.extend(logits.float().cpu().numpy())
                    scored_count += len(chunk)
                    if scored_count == len(records) or scored_count - last_reported >= 128:
                        snapshot(scored_records=scored_count)
                        last_reported = scored_count
                    check_stop()
            result = np.asarray(result)
            if result.shape != (len(records), len(labels)) or not np.isfinite(result).all():
                raise RuntimeError("Invalid full class scores")
            return result

        torch.cuda.reset_peak_memory_stats()
        while (state["epoch"] < cfg["epochs"] or state["pending_validation"]) and not state["early_stopped"]:
            if state["pending_validation"]:
                val_scores = score(encoded["validation"], "validation")
                val_y = np.array([r["label"] for r in encoded["validation"]], dtype=np.int64)
                result = classification(val_scores, val_y)
                nll = logit_nll(val_scores, val_y)
                selected = result["macro_f1"] > state["best_macro_f1"] + cfg["min_delta"]
                if abs(result["macro_f1"] - state["best_macro_f1"]) <= cfg["min_delta"] and state["best_nll"] is not None:
                    selected = nll < state["best_nll"] - 1e-6
                if selected:
                    state.update(best_macro_f1=result["macro_f1"], best_nll=nll, bad_epochs=0)
                else:
                    state["bad_epochs"] += 1
                state["pending_validation"] = False
                state["early_stopped"] = state["bad_epochs"] >= cfg["patience"]
                state["last_validation"] = {
                    "macro_f1": result["macro_f1"],
                    "accuracy": result["accuracy"],
                    "nll": nll,
                    "predicted_classes": int(len(np.unique(val_scores.argmax(axis=1)))),
                }
                atomic_json(
                    out / f"validation-epoch-{state['epoch']}.json",
                    {"classification": result, "nll": nll, "selected": selected, "n": len(val_y)},
                )
                for k, v in state["last_validation"].items():
                    writer.add_scalar("validation/" + k, v, state["global_step"])
                phase("validation_complete", validation=state["last_validation"], early_stopped=state["early_stopped"])
                checkpoint(is_best=selected)
                check_stop()
                continue

            model.train()
            batches = epoch_batches(len(encoded["train"]), cfg["batch_size"], cfg["seed"], state["epoch"])
            phase("train", epoch_index=state["epoch"])
            for batch_index in range(state["next_batch"], len(batches)):
                tick = time.monotonic()
                batch = batches[batch_index]
                optimizer.zero_grad(set_to_none=True)
                mean_loss = backward_chunked_batch(
                    model, [encoded["train"][i] for i in batch], cfg["micro_batch_size"], pad_id, "cuda:0"
                )
                check_group_gradients((encoder_params, head_params))
                norm = float(torch.nn.utils.clip_grad_norm_([*encoder_params, *head_params], 1.0))
                if not 0 < norm < float("inf"):
                    raise RuntimeError("Invalid gradient norm")
                optimizer.step()
                scheduler.step()
                torch.cuda.synchronize()
                state["global_step"] += 1
                state["samples_seen"] += len(batch)
                state["next_batch"] = batch_index + 1
                if state["next_batch"] == len(batches):
                    state.update(epoch=state["epoch"] + 1, next_batch=0, pending_validation=True)
                seconds = time.monotonic() - tick
                ema = seconds if ema is None else 0.9 * ema + 0.1 * seconds
                entry = {
                    "step": state["global_step"],
                    "samples_seen": state["samples_seen"],
                    "loss": mean_loss,
                    "seconds": seconds,
                    "samples_per_second": len(batch) / seconds,
                    "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "available_ram_gib": psutil.virtual_memory().available / 2**30,
                    "gradient_norm": norm,
                    "lr_lora": optimizer.param_groups[0]["lr"],
                    "lr_head": optimizer.param_groups[1]["lr"],
                }
                with (out / "history.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, allow_nan=False) + "\n")
                for tag, value in {
                    "train/loss": mean_loss,
                    "train/gradient_norm": norm,
                    "train/lr_encoder": entry["lr_lora"],
                    "train/lr_head": entry["lr_head"],
                    "progress/epoch": state["samples_seen"] / len(encoded["train"]),
                }.items():
                    writer.add_scalar(tag, value, state["global_step"])
                if state["global_step"] % 20 == 0 or state["pending_validation"]:
                    snapshot(phase="train", loss=mean_loss, gradient_norm=norm)
                if state["global_step"] % cfg["checkpoint_every_steps"] == 0 or state["pending_validation"]:
                    checkpoint()
                if state["global_step"] % 100 == 0 or state["global_step"] <= 3:
                    print("Training:", entry, flush=True)
                check_stop()

        finalizing = True
        phase("freeze_best_model")
        if not state["best_checkpoint"]:
            raise RuntimeError("No validated checkpoint was selected")
        load_checkpoint(out / "checkpoints", state["best_checkpoint"], model, identity)
        model.requires_grad_(False)
        model.eval()
        best_validation = score(encoded["validation"], "selected_validation")

        cal_limits = {r: cfg["role_limits"][r] for r in ("calibration_temperature", "calibration_conformal")}
        phase("prepare_independent_calibration")
        cal_rows, cal_labels = load_development(
            archive, ROOT / data["split_plan"], data["split_plan_sha256"], cal_limits, cfg["seed"], input_fields=input_fields
        )
        if tuple(cal_labels) != labels:
            raise ValueError("Calibration label coordinate mismatch")
        for role, records in cal_rows.items():
            encoded[role] = [
                {**encode_chunked_input(tokenizer, r["text"], window_size=window_size, stride=window_stride), "label": r["label"]}
                for r in records
            ]
        del cal_rows

        cal_scores = {r: score(encoded[r], r) for r in cal_limits}
        targets = {r: np.array([e["label"] for e in encoded[r]], dtype=np.int64) for r in (*cal_limits, "validation")}
        decisions = DecisionPipeline.fit(
            labels,
            cal_scores["calibration_temperature"],
            targets["calibration_temperature"],
            cal_scores["calibration_conformal"],
            targets["calibration_conformal"],
            alpha=cfg["conformal_alpha"],
        )
        prediction = decisions.predict(best_validation)
        members = prediction["member"]
        yv = targets["validation"]
        metrics = {
            "evaluation_role": "model_selection_validation_not_test",
            "n": len(yv),
            "classification": classification(best_validation, yv),
            "uncalibrated": calibration_metrics(softmax(best_validation), yv),
            "calibrated": calibration_metrics(prediction["probabilities"], yv),
            "conformal": decisions.conformal.to_dict(),
            "empirical_coverage": float(members[np.arange(len(yv)), yv].mean()),
            "mean_set_size": float(members.sum(axis=1).mean()),
            "temperature": decisions.scaler.temperature,
            "validation_predicted_classes": int(len(np.unique(prediction["order"][:, 0]))),
            "official_test_read": False,
        }
        atomic_json(out / "final_development_metrics.json", metrics)
        np.savez_compressed(
            out / "validation_predictions.npz",
            class_scores=best_validation,
            probabilities=prediction["probabilities"],
            class_order=prediction["order"],
            prediction_sets=members,
            entropy=prediction["entropy"],
            needs_review=prediction["needs_review"],
        )
        np.savez_compressed(
            out / "calibration_predictions.npz",
            temp_scores=cal_scores["calibration_temperature"],
            temp_y=targets["calibration_temperature"],
            conformal_scores=cal_scores["calibration_conformal"],
            conformal_y=targets["calibration_conformal"],
        )
        identity_rows, identity_labels = load_development(
            archive,
            ROOT / data["split_plan"],
            data["split_plan_sha256"],
            {"validation": len(encoded["validation"])},
            cfg["seed"],
            input_fields=input_fields,
        )
        if identity_labels != labels:
            raise ValueError("Prediction identity label mismatch")
        atomic_json(out / "prediction_identity.json", prediction_identity(identity_rows["validation"]))

        bundle = out / "bundle"
        model.save_weights(bundle)
        atomic_json(bundle / "labels.json", {"labels": list(labels), "label_sha256": label_hash(labels)})
        atomic_json(bundle / "postprocessors.json", decisions.to_dict())
        atomic_json(
            bundle / "inference_config.json",
            {
                "schema_version": 1,
                "model_family": "bidirectional_encoder_chunked",
                "model_dir": str(model_dir),
                "model_id": metadata["model_id"],
                "base_revision": metadata["revision"],
                "n_classes": len(labels),
                "max_sequence_length": cfg["max_sequence_length"],
                "window_size": window_size,
                "window_stride": window_stride,
                "pooling": "attention_masked_window_mean",
                "input_protocol": " + ".join(input_fields) + ", no reference label, zero truncation",
                "input_fields": input_fields,
                "label_sha256": label_hash(labels),
            },
        )
        atomic_json(bundle / "base_snapshot_manifest.json", metadata)
        seal_encoder_bundle(bundle)
        verify_encoder_bundle(bundle)
        phase(
            "complete",
            status="completed",
            best_macro_f1=state["best_macro_f1"],
            best_checkpoint=state["best_checkpoint"],
            elapsed_this_process_seconds=time.monotonic() - start,
        )
    except StopRequested as error:
        if model is not None and optimizer is not None and identity is not None and not finalizing:
            checkpoint()
        phase("stopped", status="stopped", reason=str(error))
    except Exception as error:
        phase("failed", status="failed", error_type=type(error).__name__)
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print("Training failed:", type(error).__name__, "Details in private run directory", flush=True)
        raise SystemExit(1)
    finally:
        done.set()
        if writer is not None:
            writer.close()
        if os.name == "nt":
            import ctypes

            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        run_lock.release()


if __name__ == "__main__":
    main()
