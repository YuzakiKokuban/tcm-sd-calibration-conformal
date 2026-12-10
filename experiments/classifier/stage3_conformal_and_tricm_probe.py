"""Stage 3 complete evaluation: all-7-model THR/APS/RAPS stratified conformal + paired Bootstrap + TriCM-DF cross-specialty shift & recalibration probe."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import sys
import time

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

from tcm_sd_lab.training.full_support import atomic_json, file_hash, read_json

BASELINE_DIR = ROOT / "data/private/baseline-runs/tfidf-20261208T174135.246281Z"
NEURAL_RUNS = {
    "roberta_100m_chunked": ROOT / "data/private/full-runs/roberta-wwm-ext-chunked-detection-20261209",
    "qwen35_08b": ROOT / "data/private/full-runs/qwen35-08b-detection3072-20261209",
    "qwen35_2b": ROOT / "data/private/full-runs/qwen35-2b-detection3072-20261209",
    "qwen35_4b": ROOT / "data/private/full-runs/qwen35-4b-detection3072-20261207T014144.566882Z",
    "qwen35_9b": ROOT / "data/private/full-runs/qwen35-9b-auto8-detection3072-20261209",
}
TRICM_SPEC = {
    "manifest": "data/private/tricm-df/30b1137cebb50f206d402972c90ef7ea43fcea5c/admission-20261207T1226Z/manifest.json",
    "manifest_sha256": "b970af63ce8b3506c2ca25d6e13319b1aac027d2d0edd197ec4ba19f5740deab",
}


def evaluate_conformal_variants(cal_temp_probs, cal_temp_y, cal_conf_probs, cal_conf_y, eval_probs, eval_y, strata, alpha=0.1):
    from tcm_sd_lab.uncertainty.conformal import APSScore, RAPSScore, SplitConformal, lac, select_raps_parameters, set_metrics

    out = {}
    thr = SplitConformal.fit(cal_conf_probs, cal_conf_y, alpha=alpha, score=lac)
    out["thr"] = {"conformal": thr.to_dict(), "metrics": set_metrics(thr.predict(eval_probs, score=lac), eval_y, strata)}
    for mode, randomized in (("aps_deterministic", False), ("aps_randomized", True)):
        scorer = APSScore(randomized=randomized, seed=2026)
        conf = SplitConformal.fit(cal_conf_probs, cal_conf_y, alpha=alpha, score=scorer)
        out[mode] = {
            "scorer": scorer.to_dict(),
            "conformal": conf.to_dict(),
            "metrics": set_metrics(conf.predict(eval_probs, score=scorer), eval_y, strata),
        }
    for mode, randomized in (("raps_deterministic", False), ("raps_randomized", True)):
        tuned = select_raps_parameters(cal_temp_probs, cal_temp_y, alpha=alpha, randomized=randomized, seed=42)
        scorer = RAPSScore(k_reg=tuned["k_reg"], penalty=tuned["penalty"], randomized=randomized, seed=2026)
        conf = SplitConformal.fit(cal_conf_probs, cal_conf_y, alpha=alpha, score=scorer)
        out[mode] = {
            "tuning": tuned,
            "scorer": scorer.to_dict(),
            "conformal": conf.to_dict(),
            "metrics": set_metrics(conf.predict(eval_probs, score=scorer), eval_y, strata),
        }
    return out


def score_tricm_neural(key, run_dir, tricm_rows, expected_labels):
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from tcm_sd_lab.models.decisions import DecisionPipeline, label_hash

    bundle = run_dir / "bundle"
    inf_cfg = read_json(bundle / "inference_config.json")
    label_data = read_json(bundle / "labels.json")
    if label_data["labels"] != list(expected_labels):
        raise ValueError(f"Label mismatch for {key}")
    decisions = DecisionPipeline.from_dict(read_json(bundle / "postprocessors.json"))
    model_dir = Path(inf_cfg["model_dir"])
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)

    t0 = time.monotonic()
    scores_list = []
    if inf_cfg.get("model_family") == "bidirectional_encoder_chunked":
        from tcm_sd_lab.models.encoder_classifier import (
            EncoderClassifier,
            collate_chunked_records,
            encode_chunked_input,
            verify_encoder_bundle,
        )

        verify_encoder_bundle(bundle)
        model = EncoderClassifier.fresh(model_dir, inf_cfg["n_classes"], device="cuda:0")
        model.restore_weights(bundle)
        model.eval()
        encoded = [
            encode_chunked_input(tokenizer, r["text"], window_size=inf_cfg["window_size"], stride=inf_cfg["window_stride"])
            for r in tricm_rows
        ]
        pad_id = int(tokenizer.pad_token_id)
        with torch.inference_mode():
            for i in range(0, len(encoded), 16):
                batch = collate_chunked_records(encoded[i : i + 16], pad_id, "cuda:0")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(**batch)
                scores_list.extend(logits.float().cpu().numpy())
    else:
        from tcm_sd_lab.data.classification import encode_input
        from tcm_sd_lab.models.qwen_classifier import QwenClassifier, verify_bundle

        verify_bundle(bundle)
        model = QwenClassifier.fresh(model_dir, inf_cfg["n_classes"], inf_cfg["lora_rank"], inf_cfg["lora_alpha"])
        model.restore_weights(bundle)
        model.eval()
        max_len = int(inf_cfg["max_sequence_length"])
        with torch.inference_mode():
            for i, row in enumerate(tricm_rows, 1):
                e = encode_input(tokenizer, row["text"], max_len)
                ids = torch.tensor([e["input_ids"]], dtype=torch.long, device="cuda:0")
                logits = model(ids, torch.ones_like(ids)).float().cpu().numpy()
                scores_list.append(logits[0])
                if i % 500 == 0 or i == len(tricm_rows):
                    print(f"  [{key}] TriCM-DF scored {i}/{len(tricm_rows)} ({time.monotonic()-t0:.1f}s)", flush=True)

    scores = np.asarray(scores_list, dtype=np.float32)
    del model
    torch.cuda.empty_cache()
    return scores, decisions, time.monotonic() - t0


def evaluate_tricm_shift_and_recal(scores, y, frozen_decision, alpha=0.1, seed=42):
    import numpy as np
    from tcm_sd_lab.evaluation.metrics import calibration_metrics, classification, softmax
    from tcm_sd_lab.uncertainty.calibration import TemperatureScaler
    from tcm_sd_lab.uncertainty.conformal import RAPSScore, SplitConformal, lac, select_raps_parameters

    n = len(y)
    # 50% held-out eval, 25% recal_temp, 25% recal_conf (deterministic shuffle)
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    n_temp = n // 4
    n_conf = n // 4
    i_temp = np.array(idx[:n_temp], dtype=np.int64)
    i_conf = np.array(idx[n_temp : n_temp + n_conf], dtype=np.int64)
    i_eval = np.array(idx[n_temp + n_conf :], dtype=np.int64)

    # 1. Full zero-shot on all 3,482 records + on held-out 50%
    pred_full = frozen_decision.predict(scores)
    cls_full = classification(scores, y)
    # Also compute Macro-F1 restricted to classes actually present in TriCM-DF
    present = sorted(set(y.tolist()))
    present_f1s = [cls_full["per_class"][c]["f1"] for c in present]
    macro_f1_present = float(np.mean(present_f1s))

    def pack_eval(sc, yy, probs, member):
        c = classification(sc, yy)
        cal = calibration_metrics(probs, yy)
        return {
            "n": int(len(yy)),
            "accuracy": c["accuracy"],
            "top3_accuracy": c["top3_accuracy"],
            "macro_f1_148": c["macro_f1"],
            "macro_f1_present": float(np.mean([c["per_class"][k]["f1"] for k in sorted(set(yy.tolist()))])),
            "nll": cal["nll"],
            "ece": cal["ece"],
            "brier": cal["brier"],
            "empirical_coverage": float(member[np.arange(len(yy)), yy].mean()),
            "mean_set_size": float(member.sum(axis=1).mean()),
            "review_rate": float((member.sum(axis=1) != 1).mean()),
        }

    zero_shot_all = pack_eval(scores, y, pred_full["probabilities"], pred_full["member"])
    zero_shot_all["present_classes"] = len(present)

    pred_eval_zs = frozen_decision.predict(scores[i_eval])
    zero_shot_heldout = pack_eval(scores[i_eval], y[i_eval], pred_eval_zs["probabilities"], pred_eval_zs["member"])

    # 2. Few-shot domain recalibration on i_temp (temperature + RAPS tuning) & i_conf (conformal quantile)
    recal_scaler = TemperatureScaler.fit(scores[i_temp], y[i_temp])
    p_temp = recal_scaler.predict(scores[i_temp])
    p_conf = recal_scaler.predict(scores[i_conf])
    p_eval = recal_scaler.predict(scores[i_eval])

    thr_recal = SplitConformal.fit(p_conf, y[i_conf], alpha=alpha, score=lac)
    thr_mem = thr_recal.predict(p_eval, score=lac)
    recal_thr = pack_eval(scores[i_eval], y[i_eval], p_eval, thr_mem)
    recal_thr["recal_temperature"] = float(recal_scaler.temperature)
    recal_thr["frozen_temperature"] = float(frozen_decision.scaler.temperature)

    tuned = select_raps_parameters(p_temp, y[i_temp], alpha=alpha, randomized=False, seed=42)
    raps_scorer = RAPSScore(k_reg=tuned["k_reg"], penalty=tuned["penalty"], randomized=False, seed=2026)
    raps_recal = SplitConformal.fit(p_conf, y[i_conf], alpha=alpha, score=raps_scorer)
    raps_mem = raps_recal.predict(p_eval, score=raps_scorer)
    recal_raps = pack_eval(scores[i_eval], y[i_eval], p_eval, raps_mem)
    recal_raps["raps_tuning"] = tuned

    return {
        "zero_shot_all": zero_shot_all,
        "zero_shot_heldout_50pct": zero_shot_heldout,
        "recalibrated_thr_heldout_50pct": recal_thr,
        "recalibrated_raps_heldout_50pct": recal_raps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-tricm", action="store_true")
    parser.add_argument("--only-tricm", action="store_true")
    args = parser.parse_args()

    import joblib
    import numpy as np
    from tcm_sd_lab.baselines.linear import class_scores
    from tcm_sd_lab.data.classification import development_group_map, load_development, prediction_identity
    from tcm_sd_lab.data.supplemental import load_supplemental
    from tcm_sd_lab.evaluation.metrics import calibration_metrics, classification
    from tcm_sd_lab.models.decisions import DecisionPipeline
    from tcm_sd_lab.robustness.strata import diagnostic_sensitivity_summary, fixed_frequency_strata
    from tcm_sd_lab.statistics.inference import paired_model_comparison
    from tcm_sd_lab.uncertainty.conformal import set_metrics
    from tcm_sd_lab.uncertainty.selective import risk_coverage

    out = (
        args.output
        or ROOT / "data/private/error-analysis" / ("stage3-full-summary-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ"))
    ).resolve()
    if not out.is_relative_to((ROOT / "data/private/error-analysis").resolve()):
        raise ValueError("Output must remain inside data/private/error-analysis")
    out.mkdir(parents=True, exist_ok=args.only_tricm)
    print("Stage 3 output dir:", out, flush=True)
    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

    # Load frozen TCM-SD train & validation
    ref_cfg = read_json(NEURAL_RUNS["qwen35_4b"] / "config.json")
    data_cfg = ref_cfg["data"]
    split_plan = ROOT / data_cfg["split_plan"]
    archive = split_plan.parent / "TCM_SD_train_dev.zip"
    if file_hash(archive) != data_cfg["archive_sha256"] or file_hash(split_plan) != data_cfg["split_plan_sha256"]:
        raise ValueError("Frozen data version mismatch")
    input_fields = ("chief_complaint", "description", "detection")
    rows, labels = load_development(
        archive, split_plan, data_cfg["split_plan_sha256"], {"train": 34526, "validation": 5914}, 42, input_fields=input_fields
    )
    y_val = np.array([r["label"] for r in rows["validation"]], dtype=np.int64)
    texts_val = [r["text"] for r in rows["validation"]]
    train_counts = np.bincount([r["label"] for r in rows["train"]], minlength=len(labels))
    strata = fixed_frequency_strata(train_counts, bins=(20, 100, 500))
    group_map = development_group_map(archive)
    groups = np.array([group_map[(r["source_member"], r["source_line"])] for r in rows["validation"]], dtype=np.int64)

    base_metrics = read_json(BASELINE_DIR / "metrics.json")
    if not args.only_tricm:
        print("=== Part A: All-7-model Validation Conformal Strata, Sensitivity & Paired Bootstrap ===", flush=True)
        val_summary = {}
        val_arrays = {}

        # 1. TF-IDF baselines
        for kind, key in (("svm", "tfidf_linearsvc"), ("logistic", "tfidf_sgd_logistic")):
            npz = np.load(BASELINE_DIR / f"{kind}_validation_predictions.npz")
            sc, pr, mem = npz["class_scores"], npz["probabilities"], npz["prediction_sets"]
            np.testing.assert_array_equal(npz["y"], y_val)
            val_arrays[key] = (sc, pr)
            bm = base_metrics["models"][kind]
            ev = bm["evaluation"]
            val_summary[key] = {
                "accuracy": ev["classification"]["accuracy"],
                "macro_f1": ev["classification"]["macro_f1"],
                "top3_accuracy": ev["classification"]["top3_accuracy"],
                "calibrated_nll": ev["calibrated"]["nll"],
                "calibrated_ece": ev["calibrated"]["ece"],
                "aurc": ev["risk_coverage"]["aurc"],
                "thr_set_metrics": set_metrics(mem, y_val, strata),
                "adaptive_conformal": bm.get("adaptive_conformal"),
                "diagnostic_wording_sensitivity": bm.get("diagnostic_wording_sensitivity"),
            }
            print(f"  Loaded {key}: Acc={ev['classification']['accuracy']*100:.2f}% MacF1={ev['classification']['macro_f1']*100:.2f}%", flush=True)

        # 2. All 5 neural models (100M encoder + 0.8B/2B/4B/9B)
        for key, rdir in NEURAL_RUNS.items():
            if read_json(rdir / "bundle/labels.json")["labels"] != list(labels):
                raise ValueError(f"Label mismatch: {key}")
            if read_json(rdir / "prediction_identity.json") != prediction_identity(rows["validation"]):
                raise ValueError(f"Prediction identity mismatch: {key}")
            saved = np.load(rdir / "validation_predictions.npz")
            sc, pr, mem = saved["class_scores"], saved["probabilities"], saved["prediction_sets"]
            decision = DecisionPipeline.from_dict(read_json(rdir / "bundle/postprocessors.json"))
            cal = np.load(rdir / "calibration_predictions.npz")
            cal_temp_probs = decision.scaler.predict(cal["temp_scores"])
            cal_conf_probs = decision.scaler.predict(cal["conformal_scores"])
            cls = classification(sc, y_val)
            cal_m = calibration_metrics(pr, y_val)
            rc = risk_coverage((sc.argmax(axis=1) == y_val).astype(int), pr.max(axis=1))
            val_arrays[key] = (sc, pr)
            val_summary[key] = {
                "run": rdir.name,
                "accuracy": cls["accuracy"],
                "macro_f1": cls["macro_f1"],
                "top3_accuracy": cls["top3_accuracy"],
                "calibrated_nll": cal_m["nll"],
                "calibrated_ece": cal_m["ece"],
                "temperature": float(decision.scaler.temperature),
                "aurc": rc["aurc"],
                "thr_set_metrics": set_metrics(mem, y_val, strata),
                "adaptive_conformal": evaluate_conformal_variants(
                    cal_temp_probs, cal["temp_y"], cal_conf_probs, cal["conformal_y"], pr, y_val, strata, alpha=decision.conformal.alpha
                ),
                "diagnostic_wording_sensitivity": diagnostic_sensitivity_summary(texts_val, sc, pr, mem, y_val),
            }
            raps_rand = val_summary[key]["adaptive_conformal"]["raps_randomized"]["metrics"]
            print(
                f"  Analyzed {key}: Acc={cls['accuracy']*100:.2f}% MacF1={cls['macro_f1']*100:.2f}% NLL={cal_m['nll']:.4f} ECE={cal_m['ece']:.4f} RAPS-rand_size={raps_rand['mean_set_size']:.3f}",
                flush=True,
            )

        # 3. Pre-registered paired connected-group Bootstrap comparisons
        print("=== Paired Connected-Group Bootstrap (2000 reps) ===", flush=True)
        pairs = [
            ("F1_4B_minus_LinearSVC", "qwen35_4b", "tfidf_linearsvc"),
            ("F1_4B_minus_SGD_LR", "qwen35_4b", "tfidf_sgd_logistic"),
            ("F1_4B_minus_RoBERTa100M", "qwen35_4b", "roberta_100m_chunked"),
            ("F2_2B_minus_08B", "qwen35_2b", "qwen35_08b"),
            ("F2_4B_minus_2B", "qwen35_4b", "qwen35_2b"),
            ("F2_9B_minus_4B", "qwen35_9b", "qwen35_4b"),
            ("Extra_9B_minus_RoBERTa100M", "qwen35_9b", "roberta_100m_chunked"),
        ]
        paired_results = {}
        for pname, a, b in pairs:
            sa, pa = val_arrays[a]
            sb, pb = val_arrays[b]
            paired_results[pname] = paired_model_comparison(y_val, sa, pa, sb, pb, groups, repetitions=2000, seed=2026)
            pr_res = paired_results[pname]
            print(
                f"  {pname}: dAcc={pr_res['accuracy']['point']*100:+.2f}% [{pr_res['accuracy']['lower']*100:+.2f}%, {pr_res['accuracy']['upper']*100:+.2f}%] "
                f"dMacF1={pr_res['macro_f1']['point']*100:+.2f}% [{pr_res['macro_f1']['lower']*100:+.2f}%, {pr_res['macro_f1']['upper']*100:+.2f}%] "
                f"dNLL={pr_res['nll']['point']:+.4f} [{pr_res['nll']['lower']:+.4f}, {pr_res['nll']['upper']:+.4f}]",
                flush=True,
            )

        # Save Part A immediately so even if Part B is interrupted, Part A is safe!
        part_a_report = {
            "schema_version": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "evaluation_role": "model_selection_validation_not_test",
            "official_test_read": False,
            "models": val_summary,
            "paired_bootstrap": paired_results,
        }
        atomic_json(out / "stage3_validation_summary.json", part_a_report)

    tricm_summary = None
    if not args.skip_tricm:
        print("=== Part B: TriCM-DF Cross-Specialty Shift & Few-Shot Recalibration Probe ===", flush=True)
        tricm_rows, tricm_manifest = load_supplemental(ROOT, TRICM_SPEC, data_cfg["split_plan_sha256"])
        y_tricm = np.array([r["label"] for r in tricm_rows], dtype=np.int64)
        texts_tricm = [r["text"] for r in tricm_rows]
        tricm_models = {}

        # Linear baselines on TriCM-DF
        bundle_lin = joblib.load(BASELINE_DIR / "models.joblib")
        vec = bundle_lin["vectorizer"]
        x_tricm = vec.transform(texts_tricm)
        for kind, key in (("svm", "tfidf_linearsvc"), ("logistic", "tfidf_sgd_logistic")):
            m_obj = bundle_lin["models"][kind]
            sc = class_scores(m_obj, x_tricm, kind)
            dec = DecisionPipeline.from_dict(read_json(BASELINE_DIR / f"{kind}_postprocessors.json"))
            tricm_models[key] = evaluate_tricm_shift_and_recal(sc, y_tricm, dec)
            zs = tricm_models[key]["zero_shot_all"]
            rc_t = tricm_models[key]["recalibrated_thr_heldout_50pct"]
            print(
                f"  [TriCM {key}] ZS Acc={zs['accuracy']*100:.2f}% NLL={zs['nll']:.3f} Cov={zs['empirical_coverage']*100:.1f}% -> Recal NLL={rc_t['nll']:.3f} Cov={rc_t['empirical_coverage']*100:.1f}% Size={rc_t['mean_set_size']:.2f}",
                flush=True,
            )

        # Neural models on TriCM-DF
        for key, rdir in NEURAL_RUNS.items():
            sc, dec, elapsed = score_tricm_neural(key, rdir, tricm_rows, labels)
            np.savez_compressed(out / f"tricm_scores_{key}.npz", class_scores=sc, y=y_tricm)
            res = evaluate_tricm_shift_and_recal(sc, y_tricm, dec)
            res["inference_seconds"] = round(elapsed, 2)
            tricm_models[key] = res
            zs = res["zero_shot_all"]
            rc_t = res["recalibrated_thr_heldout_50pct"]
            rc_r = res["recalibrated_raps_heldout_50pct"]
            print(
                f"  [TriCM {key}] ZS Acc={zs['accuracy']*100:.2f}% NLL={zs['nll']:.3f} Cov={zs['empirical_coverage']*100:.1f}% -> Recal-THR NLL={rc_t['nll']:.3f} Cov={rc_t['empirical_coverage']*100:.1f}% Sz={rc_t['mean_set_size']:.2f} | Recal-RAPS Cov={rc_r['empirical_coverage']*100:.1f}% Sz={rc_r['mean_set_size']:.2f}",
                flush=True,
            )

        tricm_summary = {
            "schema_version": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "official_test_read": False,
            "provenance_note": "Exploratory acupuncture experiential dataset (Shutcm-TCME/TriCMDF, 3,482 admitted records); author-declared clinical cases not independently verified; used strictly as a cross-specialty distribution-shift & recalibration probe, not a clinical gold-standard test set.",
            "n_records": len(y_tricm),
            "models": tricm_models,
        }
        atomic_json(out / "stage3_tricm_shift_probe.json", tricm_summary)

    hashes = {p.relative_to(out).as_posix(): file_hash(p) for p in out.rglob("*") if p.is_file() and p.name != "artifacts_sha256.json"}
    atomic_json(out / "artifacts_sha256.json", hashes)
    print("STAGE 3 COMPLETE:", out, flush=True)


if __name__ == "__main__":
    main()
