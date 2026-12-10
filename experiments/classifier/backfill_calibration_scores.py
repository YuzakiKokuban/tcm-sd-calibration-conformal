"""Backfill calibration_predictions.npz for an existing frozen Qwen bundle without modifying the bundle or reading Test."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
for k, v in {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
    "TOKENIZERS_PARALLELISM": "false",
}.items():
    os.environ[k] = v

from tcm_sd_lab.training.full_support import file_hash, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=ROOT / "data/private/full-runs/qwen35-4b-detection3072-20261207T014144.566882Z",
    )
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if not run.is_relative_to((ROOT / "data/private/full-runs").resolve()):
        raise ValueError("Use a private full-runs directory")
    target_npz = run / "calibration_predictions.npz"
    if target_npz.exists():
        raise FileExistsError(f"Refusing to overwrite existing {target_npz}")

    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from tcm_sd_lab.data.classification import encode_input, load_development
    from tcm_sd_lab.models.decisions import DecisionPipeline, label_hash
    from tcm_sd_lab.models.qwen_classifier import QwenClassifier, verify_bundle

    bundle = run / "bundle"
    verify_bundle(bundle)
    run_cfg = read_json(run / "config.json")
    inf_cfg = read_json(bundle / "inference_config.json")
    decisions = DecisionPipeline.from_dict(read_json(bundle / "postprocessors.json"))
    labels = tuple(read_json(bundle / "labels.json")["labels"])
    if labels != decisions.labels or inf_cfg["label_sha256"] != label_hash(labels):
        raise ValueError("Inconsistent saved class coordinates")

    data = run_cfg["data"]
    split_plan = ROOT / data["split_plan"]
    archive = split_plan.parent / "TCM_SD_train_dev.zip"
    if file_hash(archive) != data["archive_sha256"] or file_hash(split_plan) != data["split_plan_sha256"]:
        raise ValueError("Frozen data integrity mismatch")

    cal_limits = {r: run_cfg["role_limits"][r] for r in ("calibration_temperature", "calibration_conformal")}
    cal_rows, cal_labels = load_development(
        archive,
        split_plan,
        data["split_plan_sha256"],
        cal_limits,
        run_cfg["seed"],
        input_fields=run_cfg.get("input_fields"),
    )
    if tuple(cal_labels) != labels:
        raise ValueError("Calibration label coordinate mismatch")

    model_dir = ROOT / run_cfg["model_path"]
    manifest = read_json(model_dir / "snapshot_manifest.json")
    if manifest["revision"] != inf_cfg["base_revision"] or manifest["model_id"] != inf_cfg["model_id"]:
        raise ValueError("Base snapshot mismatch")

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model = QwenClassifier.fresh(model_dir, inf_cfg["n_classes"], inf_cfg["lora_rank"], inf_cfg["lora_alpha"])
    model.restore_weights(bundle)
    model.eval()

    scored = {}
    targets = {}
    with torch.inference_mode():
        for role in ("calibration_temperature", "calibration_conformal"):
            rows = cal_rows[role]
            role_scores = []
            for row in rows:
                encoded = encode_input(tokenizer, row["text"], inf_cfg["max_sequence_length"])
                ids = torch.tensor([encoded["input_ids"]], dtype=torch.long, device="cuda:0")
                logits = model(ids, torch.ones_like(ids)).float().cpu().numpy()[0]
                role_scores.append(logits)
            scored[role] = np.asarray(role_scores, dtype=np.float32)
            targets[role] = np.array([row["label"] for row in rows], dtype=np.int64)

    # Sanity-check that refitting DecisionPipeline on these backfilled calibration scores reproduces saved temperature & conformal threshold
    refit = DecisionPipeline.fit(
        labels,
        scored["calibration_temperature"],
        targets["calibration_temperature"],
        scored["calibration_conformal"],
        targets["calibration_conformal"],
        alpha=decisions.conformal.alpha,
    )
    if not np.isclose(refit.scaler.temperature, decisions.scaler.temperature, rtol=1e-4, atol=1e-4):
        raise RuntimeError("Backfilled temperature mismatch against frozen postprocessors.json")
    if not np.isclose(refit.conformal.threshold, decisions.conformal.threshold, rtol=1e-4, atol=1e-4):
        raise RuntimeError("Backfilled conformal threshold mismatch against frozen postprocessors.json")

    np.savez_compressed(
        target_npz,
        temp_scores=scored["calibration_temperature"],
        temp_y=targets["calibration_temperature"],
        conformal_scores=scored["calibration_conformal"],
        conformal_y=targets["calibration_conformal"],
    )
    print("Backfilled and verified:", target_npz, flush=True)


if __name__ == "__main__":
    main()
