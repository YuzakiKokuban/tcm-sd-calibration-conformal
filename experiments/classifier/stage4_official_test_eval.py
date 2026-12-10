"""Stage 4: Pre-registration SHA-256 lock, official test.json verification, and ONE-SHOT blind test evaluation with Holm-Bonferroni correction."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile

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

DATA_DIR = ROOT / "data/private/tcm-sd/72a89518392ec28f5dc1c8ed252a6c127ca2145b"
ARCHIVE_PATH = DATA_DIR / "TCM_SD_train_dev.zip"
SPLIT_PLAN_PATH = DATA_DIR / "development_split.jsonl"
TEST_NO_ANSWER_PATH = DATA_DIR / "test_no_answer.json"
TEST_OFFICIAL_PATH = DATA_DIR / "test.json"
EXPECTED_ARCHIVE_SHA = "154967d4f44852ae3acc48dfc556da8ce7215aa17d1a6821764f0db61bc4c81a"
EXPECTED_SPLIT_SHA = "908a85a8677a00ed0a28f9b4618896f08e5fbd58b482ff3e7e10cd58b40814a4"

BASELINE_DET_DIR = ROOT / "data/private/baseline-runs/tfidf-20261208T174135.246281Z"
BASELINE_CC_DESC_DIR = ROOT / "data/private/baseline-runs/tfidf-20261206T035803.863226Z"

NEURAL_MODELS = {
    "roberta_100m_chunked": {
        "dir": ROOT / "data/private/full-runs/roberta-wwm-ext-chunked-detection-20261209",
        "family": "encoder",
        "input_fields": ("chief_complaint", "description", "detection"),
    },
    "qwen35_08b": {
        "dir": ROOT / "data/private/full-runs/qwen35-08b-detection3072-20261209",
        "family": "qwen",
        "input_fields": ("chief_complaint", "description", "detection"),
    },
    "qwen35_2b": {
        "dir": ROOT / "data/private/full-runs/qwen35-2b-detection3072-20261209",
        "family": "qwen",
        "input_fields": ("chief_complaint", "description", "detection"),
    },
    "qwen35_4b": {
        "dir": ROOT / "data/private/full-runs/qwen35-4b-detection3072-20261207T014144.566882Z",
        "family": "qwen",
        "input_fields": ("chief_complaint", "description", "detection"),
    },
    "qwen35_9b": {
        "dir": ROOT / "data/private/full-runs/qwen35-9b-auto8-detection3072-20261209",
        "family": "qwen",
        "input_fields": ("chief_complaint", "description", "detection"),
    },
    "qwen35_4b_512_cc_desc": {
        "dir": ROOT / "data/private/full-runs/qwen35-4b-full-20261204",
        "family": "qwen",
        "input_fields": ("chief_complaint", "description"),
    },
}

LINEAR_MODELS = {
    "tfidf_linearsvc": {"dir": BASELINE_DET_DIR, "kind": "svm", "input_fields": ("chief_complaint", "description", "detection")},
    "tfidf_sgd_logistic": {"dir": BASELINE_DET_DIR, "kind": "logistic", "input_fields": ("chief_complaint", "description", "detection")},
    "tfidf_cc_desc_linearsvc": {"dir": BASELINE_CC_DESC_DIR, "kind": "svm", "input_fields": ("chief_complaint", "description")},
    "tfidf_cc_desc_sgd_logistic": {"dir": BASELINE_CC_DESC_DIR, "kind": "logistic", "input_fields": ("chief_complaint", "description")},
}


def build_pre_unblinding_lock(out_dir: Path):
    from tcm_sd_lab.models.encoder_classifier import verify_encoder_bundle
    from tcm_sd_lab.models.qwen_classifier import verify_bundle

    if file_hash(ARCHIVE_PATH) != EXPECTED_ARCHIVE_SHA or file_hash(SPLIT_PLAN_PATH) != EXPECTED_SPLIT_SHA:
        raise ValueError("Frozen development data SHA-256 mismatch")

    lock = {
        "schema_version": 1,
        "locked_utc": datetime.now(timezone.utc).isoformat(),
        "official_test_read": False,
        "frozen_data": {
            "archive_sha256": EXPECTED_ARCHIVE_SHA,
            "split_plan_sha256": EXPECTED_SPLIT_SHA,
            "test_no_answer_sha256": file_hash(TEST_NO_ANSWER_PATH),
        },
        "models": {},
    }
    for key, spec in LINEAR_MODELS.items():
        d = spec["dir"]
        kind = spec["kind"]
        lock["models"][key] = {
            "run_dir": d.name,
            "input_fields": list(spec["input_fields"]),
            "models_joblib_sha256": file_hash(d / "models.joblib"),
            "postprocessors_sha256": file_hash(d / f"{kind}_postprocessors.json"),
            "artifacts_sha256_file": file_hash(d / "artifacts_sha256.json"),
        }
    for key, spec in NEURAL_MODELS.items():
        d = spec["dir"]
        bundle = d / "bundle"
        if spec["family"] == "encoder":
            verify_encoder_bundle(bundle)
        else:
            verify_bundle(bundle)
        lock["models"][key] = {
            "run_dir": d.name,
            "family": spec["family"],
            "input_fields": list(spec["input_fields"]),
            "bundle_sha256_file": file_hash(bundle / "bundle_sha256.json"),
            "postprocessors_sha256": file_hash(bundle / "postprocessors.json"),
            "inference_config_sha256": file_hash(bundle / "inference_config.json"),
            "has_calibration_predictions": (d / "calibration_predictions.npz").exists(),
        }
    atomic_json(out_dir / "pre_unblinding_lock_manifest.json", lock)
    print("PRE-UNBLINDING LOCK VERIFIED AND SAVED:", out_dir / "pre_unblinding_lock_manifest.json", flush=True)
    return lock


def verify_and_load_official_test(labels):
    from tcm_sd_lab.data.dataset import normalize

    if not TEST_OFFICIAL_PATH.exists():
        raise FileNotFoundError(f"Official test.json not found at {TEST_OFFICIAL_PATH}")
    no_ans_rows = [json.loads(line) for line in TEST_NO_ANSWER_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    ans_rows = [json.loads(line) for line in TEST_OFFICIAL_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(ans_rows) != len(no_ans_rows) or len(ans_rows) != 5486:
        raise ValueError(f"Expected 5486 test rows, got ans={len(ans_rows)} no_ans={len(no_ans_rows)}")

    label_to_id = {lbl: i for i, lbl in enumerate(labels)}
    for idx, (a, b) in enumerate(zip(ans_rows, no_ans_rows), 1):
        for field in ("user_id", "chief_complaint", "description", "detection"):
            if normalize(str(a.get(field, ""))) != normalize(str(b.get(field, ""))):
                raise ValueError(f"Row {idx} mismatch on {field} between test.json and test_no_answer.json")
        lbl = a.get("norm_syndrome", "").strip()
        if lbl not in label_to_id:
            raise ValueError(f"Row {idx} label not in frozen 148 training labels")

    # Verify zero exact connected-component overlap with the 4 active development roles
    active_roles = {"train", "validation", "calibration_temperature", "calibration_conformal"}
    assigned = {}
    for line in SPLIT_PLAN_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        assigned[(r["source_member"], r["source_line"])] = r["role"]

    dev_users = set()
    dev_histories = set()
    with ZipFile(ARCHIVE_PATH) as z:
        for member in ("train.json", "dev.json"):
            with z.open(member) as stream:
                for number, raw in enumerate(stream, 1):
                    if assigned.get((member, number)) not in active_roles:
                        continue
                    row = json.loads(raw)
                    u = normalize(row.get("user_id", ""))
                    h = normalize(row.get("chief_complaint", "") + "\n" + row.get("description", ""))
                    if u:
                        dev_users.add(u)
                    if h:
                        dev_histories.add(h)

    user_overlap = 0
    hist_overlap = 0
    # Build connected-component groups within official test.json
    parents = list(range(len(ans_rows)))
    lookup = {}

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, row in enumerate(ans_rows):
        u = normalize(row.get("user_id", ""))
        h = normalize(row.get("chief_complaint", "") + "\n" + row.get("description", ""))
        if u and u in dev_users:
            user_overlap += 1
        if h and h in dev_histories:
            hist_overlap += 1
        for key in (("u", u), ("h", h)):
            if not key[1]:
                continue
            m = lookup.setdefault(key, i)
            parents[root(i)] = root(m)

    if user_overlap != 0 or hist_overlap != 0:
        raise RuntimeError(f"Leakage detected with active development roles: user={user_overlap}, history={hist_overlap}")

    comp_map = {}
    test_groups = []
    for i in range(len(ans_rows)):
        r = root(i)
        test_groups.append(comp_map.setdefault(r, len(comp_map)))

    verification = {
        "test_json_sha256": file_hash(TEST_OFFICIAL_PATH),
        "test_no_answer_sha256": file_hash(TEST_NO_ANSWER_PATH),
        "n_records": len(ans_rows),
        "n_connected_groups": len(comp_map),
        "row_order_and_input_match": True,
        "active_dev_user_overlap": user_overlap,
        "active_dev_history_overlap": hist_overlap,
    }
    print("OFFICIAL TEST VERIFIED:", verification, flush=True)
    return ans_rows, test_groups, verification


def paired_bootstrap_with_pvalue(y, s_a, p_a, s_b, p_b, groups, repetitions=2000, seed=2026):
    import numpy as np
    from tcm_sd_lab.evaluation.metrics import macro_f1_from_counts, row_nll

    groups = np.asarray(groups)
    _, membership = np.unique(groups, return_inverse=True)
    count = int(membership.max()) + 1
    grouped = [[] for _ in range(count)]
    for idx, code in enumerate(membership):
        grouped[code].append(idx)
    group_indices = [np.asarray(indices) for indices in grouped]

    pred_a = s_a.argmax(axis=1)
    pred_b = s_b.argmax(axis=1)
    acc_diff = (pred_a == y).astype(float) - (pred_b == y).astype(float)
    nll_diff = row_nll(p_a, y) - row_nll(p_b, y)
    n_classes = s_a.shape[1]

    def macro(idx, pred):
        sy = y[idx]
        return macro_f1_from_counts(np.bincount(sy * n_classes + pred[idx], minlength=n_classes * n_classes).reshape(n_classes, n_classes))

    all_idx = np.arange(len(y))
    pt_acc = float(np.mean(acc_diff))
    pt_mf1 = float(macro(all_idx, pred_a) - macro(all_idx, pred_b))
    pt_nll = float(np.mean(nll_diff))

    rng = np.random.default_rng(seed)
    d_acc = np.empty(repetitions, dtype=float)
    d_mf1 = np.empty(repetitions, dtype=float)
    d_nll = np.empty(repetitions, dtype=float)
    for rep in range(repetitions):
        sampled = rng.integers(count, size=count)
        idx = np.concatenate([group_indices[c] for c in sampled])
        d_acc[rep] = float(np.mean(acc_diff[idx]))
        d_mf1[rep] = float(macro(idx, pred_a) - macro(idx, pred_b))
        d_nll[rep] = float(np.mean(nll_diff[idx]))

    def summarize(pt, draws):
        lo, hi = np.quantile(draws, [0.025, 0.975])
        # Two-sided paired percentile bootstrap p-value
        p_pos = (1.0 + np.sum(draws >= 0.0)) / (repetitions + 1.0)
        p_neg = (1.0 + np.sum(draws <= 0.0)) / (repetitions + 1.0)
        pval = float(min(1.0, 2.0 * min(p_pos, p_neg)))
        return {"point": pt, "lower": float(lo), "upper": float(hi), "p_value": pval, "repetitions": repetitions, "n_groups": count}

    return {
        "accuracy": summarize(pt_acc, d_acc),
        "macro_f1": summarize(pt_mf1, d_mf1),
        "nll": summarize(pt_nll, d_nll),
    }


def evaluate_conformal_variants(cal_temp_probs, cal_temp_y, cal_conf_probs, cal_conf_y, eval_probs, eval_y, strata, alpha=0.1):
    from tcm_sd_lab.uncertainty.conformal import APSScore, RAPSScore, SplitConformal, lac, select_raps_parameters, set_metrics

    out = {}
    thr = SplitConformal.fit(cal_conf_probs, cal_conf_y, alpha=alpha, score=lac)
    out["thr"] = {"conformal": thr.to_dict(), "metrics": set_metrics(thr.predict(eval_probs, score=lac), eval_y, strata)}
    for mode, randomized in (("aps_deterministic", False), ("aps_randomized", True)):
        scorer = APSScore(randomized=randomized, seed=2026)
        conf = SplitConformal.fit(cal_conf_probs, cal_conf_y, alpha=alpha, score=scorer)
        out[mode] = {"scorer": scorer.to_dict(), "conformal": conf.to_dict(), "metrics": set_metrics(conf.predict(eval_probs, score=scorer), eval_y, strata)}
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


def score_neural_on_test(key, spec, test_rows, expected_labels):
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from tcm_sd_lab.data.classification import format_input
    from tcm_sd_lab.models.decisions import DecisionPipeline

    run_dir = spec["dir"]
    bundle = run_dir / "bundle"
    inf_cfg = read_json(bundle / "inference_config.json")
    if read_json(bundle / "labels.json")["labels"] != list(expected_labels):
        raise ValueError(f"Label mismatch for {key}")
    decisions = DecisionPipeline.from_dict(read_json(bundle / "postprocessors.json"))
    model_dir = Path(inf_cfg["model_dir"])
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    texts = [format_input(r, spec["input_fields"]) for r in test_rows]

    t0 = time.monotonic()
    scores_list = []
    if spec["family"] == "encoder":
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
        encoded = [encode_chunked_input(tokenizer, txt, window_size=inf_cfg["window_size"], stride=inf_cfg["window_stride"]) for txt in texts]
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
            for i, txt in enumerate(texts, 1):
                e = encode_input(tokenizer, txt, max_len)
                ids = torch.tensor([e["input_ids"]], dtype=torch.long, device="cuda:0")
                logits = model(ids, torch.ones_like(ids)).float().cpu().numpy()
                scores_list.append(logits[0])
                if i % 1000 == 0 or i == len(texts):
                    print(f"  [{key}] Official Test scored {i}/{len(texts)} ({time.monotonic()-t0:.1f}s)", flush=True)

    scores = np.asarray(scores_list, dtype=np.float32)
    del model
    torch.cuda.empty_cache()
    return scores, decisions, texts, time.monotonic() - t0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/private/official-test-eval-20261210")
    parser.add_argument("--lock-only", action="store_true")
    args = parser.parse_args()

    out = args.output.resolve()
    if not out.is_relative_to((ROOT / "data/private").resolve()):
        raise ValueError("Output must remain inside data/private")
    out.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

    lock = build_pre_unblinding_lock(out)
    if args.lock_only:
        return

    import joblib
    import numpy as np
    from tcm_sd_lab.baselines.linear import class_scores
    from tcm_sd_lab.data.classification import format_input, load_development
    from tcm_sd_lab.evaluation.metrics import calibration_metrics, classification
    from tcm_sd_lab.models.decisions import DecisionPipeline
    from tcm_sd_lab.robustness.strata import diagnostic_sensitivity_summary, fixed_frequency_strata
    from tcm_sd_lab.statistics.inference import holm
    from tcm_sd_lab.uncertainty.conformal import set_metrics
    from tcm_sd_lab.uncertainty.selective import risk_coverage

    # Load frozen train counts for strata + labels
    train_rows, labels = load_development(
        ARCHIVE_PATH, SPLIT_PLAN_PATH, EXPECTED_SPLIT_SHA, {"train": 34526}, 42, input_fields=("chief_complaint", "description", "detection")
    )
    train_counts = np.bincount([r["label"] for r in train_rows["train"]], minlength=len(labels))
    strata = fixed_frequency_strata(train_counts, bins=(20, 100, 500))
    label_to_id = {lbl: i for i, lbl in enumerate(labels)}

    # Verify & load official test.json (ONE-SHOT UNBLINDING)
    test_rows, test_groups, test_verification = verify_and_load_official_test(labels)
    y_test = np.array([label_to_id[r["norm_syndrome"].strip()] for r in test_rows], dtype=np.int64)
    test_groups = np.asarray(test_groups, dtype=np.int64)

    models_out = {}
    test_arrays = {}

    def summarize_model(key, sc, dec, texts, cal_npz_path=None, elapsed=0.0):
        pred = dec.predict(sc)
        pr = pred["probabilities"]
        mem = pred["member"]
        cls = classification(sc, y_test)
        cal_m = calibration_metrics(pr, y_test)
        rc = risk_coverage((sc.argmax(axis=1) == y_test).astype(int), pr.max(axis=1))
        entry = {
            "n": int(len(y_test)),
            "accuracy": cls["accuracy"],
            "macro_f1": cls["macro_f1"],
            "weighted_f1": cls["weighted_f1"],
            "top3_accuracy": cls["top3_accuracy"],
            "top5_accuracy": cls["top5_accuracy"],
            "mrr": cls["mrr"],
            "predicted_classes": int(len(np.unique(sc.argmax(axis=1)))),
            "calibrated_nll": cal_m["nll"],
            "calibrated_ece": cal_m["ece"],
            "calibrated_brier": cal_m["brier"],
            "temperature": float(dec.scaler.temperature),
            "aurc": rc["aurc"],
            "review_rate_thr": float(pred["needs_review"].mean()),
            "thr_set_metrics": set_metrics(mem, y_test, strata),
            "diagnostic_wording_sensitivity": diagnostic_sensitivity_summary(texts, sc, pr, mem, y_test),
            "inference_seconds": round(elapsed, 2),
        }
        if cal_npz_path is not None and Path(cal_npz_path).exists():
            cal = np.load(cal_npz_path)
            cal_temp_probs = dec.scaler.predict(cal["temp_scores"])
            cal_conf_probs = dec.scaler.predict(cal["conformal_scores"])
            entry["adaptive_conformal"] = evaluate_conformal_variants(
                cal_temp_probs, cal["temp_y"], cal_conf_probs, cal["conformal_y"], pr, y_test, strata, alpha=dec.conformal.alpha
            )
        test_arrays[key] = (sc, pr)
        np.savez_compressed(out / f"test_scores_{key}.npz", class_scores=sc, probabilities=pr, prediction_sets=mem, y=y_test)
        print(
            f"  [OFFICIAL TEST {key}] Acc={cls['accuracy']*100:.2f}% MacF1={cls['macro_f1']*100:.2f}% Top3={cls['top3_accuracy']*100:.2f}% "
            f"CalNLL={cal_m['nll']:.4f} ECE={cal_m['ece']:.4f} THR_Cov={entry['thr_set_metrics']['empirical_coverage']*100:.2f}% "
            f"THR_Sz={entry['thr_set_metrics']['mean_set_size']:.3f}",
            flush=True,
        )
        return entry

    # 1. Empirical Prior
    prior = train_counts / train_counts.sum()
    prior_scores = np.tile(np.log(prior), (len(y_test), 1))
    cal_rows, _ = load_development(
        ARCHIVE_PATH,
        SPLIT_PLAN_PATH,
        EXPECTED_SPLIT_SHA,
        {"calibration_temperature": 2852, "calibration_conformal": 2865},
        42,
        input_fields=("chief_complaint", "description", "detection"),
    )
    prior_dec = DecisionPipeline.fit(
        labels,
        np.tile(np.log(prior), (2852, 1)),
        np.array([r["label"] for r in cal_rows["calibration_temperature"]], dtype=np.int64),
        np.tile(np.log(prior), (2865, 1)),
        np.array([r["label"] for r in cal_rows["calibration_conformal"]], dtype=np.int64),
        alpha=0.1,
    )
    texts_det = [format_input(r, ("chief_complaint", "description", "detection")) for r in test_rows]
    models_out["empirical_prior"] = summarize_model("empirical_prior", prior_scores, prior_dec, texts_det)

    # 2. All 4 Linear TF-IDF models (2 detection + 2 cc+desc F3 ablations)
    loaded_joblibs = {}
    for key, spec in LINEAR_MODELS.items():
        d = spec["dir"]
        if d not in loaded_joblibs:
            loaded_joblibs[d] = joblib.load(d / "models.joblib")
        jb = loaded_joblibs[d]
        texts = [format_input(r, spec["input_fields"]) for r in test_rows]
        t0 = time.monotonic()
        x = jb["vectorizer"].transform(texts)
        sc = class_scores(jb["models"][spec["kind"]], x, spec["kind"])
        elapsed = time.monotonic() - t0
        dec = DecisionPipeline.from_dict(read_json(d / f"{spec['kind']}_postprocessors.json"))
        cal_npz = d / f"{spec['kind']}_calibration_predictions.npz"
        models_out[key] = summarize_model(key, sc, dec, texts, cal_npz_path=cal_npz, elapsed=elapsed)

    # 3. All 6 Neural models (RoBERTa-100M + Qwen 0.8B/2B/4B/9B + Qwen 4B 512 cc+desc F3 ablation)
    for key, spec in NEURAL_MODELS.items():
        sc, dec, texts, elapsed = score_neural_on_test(key, spec, test_rows, labels)
        cal_npz = spec["dir"] / "calibration_predictions.npz"
        models_out[key] = summarize_model(key, sc, dec, texts, cal_npz_path=cal_npz, elapsed=elapsed)

    # 4. Pre-registered Connected-Group Paired Bootstrap + Holm-Bonferroni Family-Wise Correction
    print("=== Official Test Pre-Registered Families (F1, F2, F3) + Holm-Bonferroni ===", flush=True)
    families = {
        "F1_paradigm_detection": [
            ("4B_minus_LinearSVC", "qwen35_4b", "tfidf_linearsvc"),
            ("4B_minus_SGD_LR", "qwen35_4b", "tfidf_sgd_logistic"),
            ("4B_minus_RoBERTa100M", "qwen35_4b", "roberta_100m_chunked"),
        ],
        "F2_homologous_scaling": [
            ("2B_minus_08B", "qwen35_2b", "qwen35_08b"),
            ("4B_minus_2B", "qwen35_4b", "qwen35_2b"),
            ("9B_minus_4B", "qwen35_9b", "qwen35_4b"),
        ],
        "F3_input_completeness": [
            ("4B_det3072_minus_4B_ccdesc512", "qwen35_4b", "qwen35_4b_512_cc_desc"),
            ("LinearSVC_det_minus_ccdesc", "tfidf_linearsvc", "tfidf_cc_desc_linearsvc"),
            ("SGD_LR_det_minus_ccdesc", "tfidf_sgd_logistic", "tfidf_cc_desc_sgd_logistic"),
        ],
    }
    family_results = {}
    for fam_name, comparisons in families.items():
        fam_out = {}
        for cname, a, b in comparisons:
            sa, pa = test_arrays[a]
            sb, pb = test_arrays[b]
            fam_out[cname] = paired_bootstrap_with_pvalue(y_test, sa, pa, sb, pb, test_groups, repetitions=2000, seed=2026)
        # Apply Holm-Bonferroni within each family for each endpoint (accuracy, macro_f1, nll)
        cnames = [c[0] for c in comparisons]
        for metric in ("accuracy", "macro_f1", "nll"):
            raw_ps = [fam_out[cn][metric]["p_value"] for cn in cnames]
            adj_ps = holm(raw_ps).tolist()
            for cn, ap in zip(cnames, adj_ps):
                fam_out[cn][metric]["p_holm"] = float(ap)
        family_results[fam_name] = fam_out
        print(f"--- {fam_name} ---", flush=True)
        for cn in cnames:
            r = fam_out[cn]
            print(
                f"  {cn}: dAcc={r['accuracy']['point']*100:+.2f}% [{r['accuracy']['lower']*100:+.2f}%, {r['accuracy']['upper']*100:+.2f}%] (p_holm={r['accuracy']['p_holm']:.4f}) | "
                f"dMacF1={r['macro_f1']['point']*100:+.2f}% [{r['macro_f1']['lower']*100:+.2f}%, {r['macro_f1']['upper']*100:+.2f}%] (p_holm={r['macro_f1']['p_holm']:.4f}) | "
                f"dNLL={r['nll']['point']:+.4f} [{r['nll']['lower']:+.4f}, {r['nll']['upper']:+.4f}] (p_holm={r['nll']['p_holm']:.4f})",
                flush=True,
            )

    final_report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_role": "official_blind_test_one_shot",
        "official_test_read": True,
        "pre_unblinding_lock_sha256": file_hash(out / "pre_unblinding_lock_manifest.json"),
        "test_verification": test_verification,
        "models": models_out,
        "preregistered_families": family_results,
    }
    atomic_json(out / "official_test_results.json", final_report)
    hashes = {p.relative_to(out).as_posix(): file_hash(p) for p in out.rglob("*") if p.is_file() and p.name != "artifacts_sha256.json"}
    atomic_json(out / "artifacts_sha256.json", hashes)
    print("STAGE 4 OFFICIAL BLIND TEST COMPLETE:", out, flush=True)


if __name__ == "__main__":
    main()
