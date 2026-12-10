"""Pure-CPU post-hoc analysis: stratum-conditional conformal coverage, diagnostic wording sensitivity, and paired 4B ablations."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tcm_sd_lab.training.full_support import atomic_json, file_hash, read_json


def evaluate_conformal_variants(cal_temp_probs, cal_temp_y, cal_conf_probs, cal_conf_y, eval_probs, eval_y, strata, alpha=0.1):
    from tcm_sd_lab.uncertainty.conformal import APSScore, RAPSScore, SplitConformal, lac, select_raps_parameters, set_metrics

    out = {}
    thr = SplitConformal.fit(cal_conf_probs, cal_conf_y, alpha=alpha, score=lac)
    out["thr"] = {
        "conformal": thr.to_dict(),
        "metrics": set_metrics(thr.predict(eval_probs, score=lac), eval_y, strata),
    }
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


def analyze_run(run_dir: Path, archive: Path, split_plan: Path, groups):
    import numpy as np
    from tcm_sd_lab.data.classification import load_development, prediction_identity
    from tcm_sd_lab.models.decisions import DecisionPipeline
    from tcm_sd_lab.robustness.strata import diagnostic_sensitivity_summary, fixed_frequency_strata
    from tcm_sd_lab.uncertainty.conformal import set_metrics

    cfg = read_json(run_dir / "config.json")
    data = cfg["data"]
    if file_hash(archive) != data["archive_sha256"] or file_hash(split_plan) != data["split_plan_sha256"]:
        raise ValueError("Frozen data version mismatch")
    input_fields = tuple(cfg.get("input_fields") or ("chief_complaint", "description"))
    limits = {r: cfg["role_limits"][r] for r in ("train", "validation")}
    rows, labels = load_development(archive, split_plan, data["split_plan_sha256"], limits, cfg["seed"], input_fields=input_fields)
    if read_json(run_dir / "bundle/labels.json")["labels"] != list(labels):
        raise ValueError("Label coordinates mismatch")
    if read_json(run_dir / "prediction_identity.json") != prediction_identity(rows["validation"]):
        raise ValueError("Validation row identity mismatch")

    y = np.array([row["label"] for row in rows["validation"]], dtype=np.int64)
    texts = [row["text"] for row in rows["validation"]]
    train_counts = np.bincount([row["label"] for row in rows["train"]], minlength=len(labels))
    strata = fixed_frequency_strata(train_counts, bins=(20, 100, 500))

    saved = np.load(run_dir / "validation_predictions.npz")
    scores = saved["class_scores"]
    probs = saved["probabilities"]
    member = saved["prediction_sets"]

    decision = DecisionPipeline.from_dict(read_json(run_dir / "bundle/postprocessors.json"))
    replay = decision.predict(scores)
    np.testing.assert_array_equal(replay["probabilities"], probs)
    np.testing.assert_array_equal(replay["member"], member)

    summary = {
        "run": run_dir.name,
        "input_fields": list(input_fields),
        "max_sequence_length": cfg["max_sequence_length"],
        "has_supplemental_train": "supplemental_train" in cfg,
        "thr_validation_set_metrics": set_metrics(member, y, strata),
        "diagnostic_wording_sensitivity": diagnostic_sensitivity_summary(texts, scores, probs, member, y),
    }

    cal_npz = run_dir / "calibration_predictions.npz"
    if cal_npz.exists():
        cal = np.load(cal_npz)
        cal_temp_probs = decision.scaler.predict(cal["temp_scores"])
        cal_conf_probs = decision.scaler.predict(cal["conformal_scores"])
        summary["adaptive_conformal"] = evaluate_conformal_variants(
            cal_temp_probs,
            cal["temp_y"],
            cal_conf_probs,
            cal["conformal_y"],
            probs,
            y,
            strata,
            alpha=decision.conformal.alpha,
        )

    return summary, y, scores, probs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    import numpy as np
    from tcm_sd_lab.data.classification import development_group_map, load_development
    from tcm_sd_lab.statistics.inference import paired_model_comparison

    out = (
        args.output
        or ROOT / "data/private/error-analysis" / ("stage1-sensitivity-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ"))
    ).resolve()
    if not out.is_relative_to((ROOT / "data/private/error-analysis").resolve()):
        raise ValueError("Use a private error-analysis directory")
    out.mkdir(parents=True, exist_ok=False)

    base_run = ROOT / "data/private/full-runs/qwen35-4b-full-20261204"
    det_run = ROOT / "data/private/full-runs/qwen35-4b-detection3072-20261207T014144.566882Z"
    tricm_run = ROOT / "data/private/full-runs/qwen35-4b-20261207T122144.652027Z"

    cfg = read_json(det_run / "config.json")
    split_plan = ROOT / cfg["data"]["split_plan"]
    archive = split_plan.parent / "TCM_SD_train_dev.zip"
    val_rows, _ = load_development(
        archive, split_plan, cfg["data"]["split_plan_sha256"], {"validation": cfg["role_limits"]["validation"]}, cfg["seed"]
    )
    group_map = development_group_map(archive)
    groups = np.array([group_map[(row["source_member"], row["source_line"])] for row in val_rows["validation"]], dtype=np.int64)

    runs_out = {}
    arrays = {}
    for key, path in (("qwen4b_512_cc_desc", base_run), ("qwen4b_3072_detection", det_run), ("qwen4b_3072_detection_tricm", tricm_run)):
        if path.exists() and (path / "validation_predictions.npz").exists():
            summary, y, scores, probs = analyze_run(path, archive, split_plan, groups)
            runs_out[key] = summary
            arrays[key] = (y, scores, probs)

    paired = {}
    if "qwen4b_3072_detection" in arrays and "qwen4b_512_cc_desc" in arrays:
        y_det, s_det, p_det = arrays["qwen4b_3072_detection"]
        y_base, s_base, p_base = arrays["qwen4b_512_cc_desc"]
        np.testing.assert_array_equal(y_det, y_base)
        paired["detection3072_minus_512_cc_desc"] = paired_model_comparison(
            y_det, s_det, p_det, s_base, p_base, groups, repetitions=2000, seed=2026
        )
    if "qwen4b_3072_detection_tricm" in arrays and "qwen4b_3072_detection" in arrays:
        y_tri, s_tri, p_tri = arrays["qwen4b_3072_detection_tricm"]
        y_det, s_det, p_det = arrays["qwen4b_3072_detection"]
        np.testing.assert_array_equal(y_tri, y_det)
        paired["tricm_supplement_minus_pure_detection3072"] = paired_model_comparison(
            y_tri, s_tri, p_tri, s_det, p_det, groups, repetitions=2000, seed=2026
        )

    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_role": "model_selection_validation_not_test",
        "official_test_read": False,
        "runs": runs_out,
        "paired_bootstrap_comparisons": paired,
    }
    atomic_json(out / "metrics.json", report)
    hashes = {p.relative_to(out).as_posix(): file_hash(p) for p in out.rglob("*") if p.is_file() and p.name != "artifacts_sha256.json"}
    atomic_json(out / "artifacts_sha256.json", hashes)
    print("Complete:", out, flush=True)


if __name__ == "__main__":
    main()
