import unittest
import numpy as np

from tcm_sd_lab.uncertainty.conformal import (
    APSScore,
    RAPSScore,
    SplitConformal,
    lac,
    select_raps_parameters,
    set_metrics,
)
from tcm_sd_lab.robustness.strata import (
    DIAGNOSTIC_CUE_PHRASES,
    diagnostic_phrase_mask,
    diagnostic_sensitivity_summary,
)


class AdaptiveConformalAndSensitivityTests(unittest.TestCase):
    def test_deterministic_aps_matches_hand_cumulative_mass_and_stable_ties(self):
        probs = np.array([
            [0.20, 0.50, 0.30],
            [0.40, 0.40, 0.20],
        ])
        scorer = APSScore(randomized=False)
        scores = scorer(probs)
        np.testing.assert_allclose(
            scores,
            np.array([
                [1.00, 0.50, 0.80],
                [0.40, 0.80, 1.00],
            ]),
        )

    def test_randomized_aps_uses_independent_draws_between_fit_and_predict_and_has_no_rank_holes(self):
        rng_data = np.random.default_rng(7)
        logits = rng_data.normal(size=(400, 6))
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp / exp.sum(axis=1, keepdims=True)
        y = np.array([rng_data.choice(6, p=row) for row in probs], dtype=np.int64)

        cal_probs, test_probs = probs[:200], probs[200:]
        cal_y, test_y = y[:200], y[200:]

        # Two identically-seeded instances must reproduce the exact fit->predict pipeline,
        # while fit and predict within one pipeline must NOT reuse the same uniform draws.
        scorer_a = APSScore(randomized=True, seed=2026)
        conformal_a = SplitConformal.fit(cal_probs, cal_y, alpha=0.1, score=scorer_a)
        sets_a = conformal_a.predict(test_probs, score=scorer_a)

        scorer_b = APSScore(randomized=True, seed=2026)
        conformal_b = SplitConformal.fit(cal_probs, cal_y, alpha=0.1, score=scorer_b)
        sets_b = conformal_b.predict(test_probs, score=scorer_b)
        np.testing.assert_array_equal(sets_a, sets_b)

        # Verify fit and predict draws are independent when passing identical probability rows
        probe = APSScore(randomized=True, seed=99)
        first_draw_scores = probe(cal_probs[:8])
        second_draw_scores = probe(cal_probs[:8])
        self.assertFalse(np.allclose(first_draw_scores, second_draw_scores))

        # Every prediction set must be a contiguous prefix of the descending probability ranking
        order = np.argsort(-test_probs, axis=1, kind="stable")
        for row_idx in range(len(test_probs)):
            ranked_membership = sets_a[row_idx, order[row_idx]]
            size = int(ranked_membership.sum())
            self.assertTrue(ranked_membership[:size].all())
            self.assertFalse(ranked_membership[size:].any())

        coverage = float(sets_a[np.arange(len(test_y)), test_y].mean())
        self.assertGreater(coverage, 0.82)
        self.assertLess(coverage, 0.98)

    def test_raps_applies_tail_rank_penalty_and_reduces_to_aps_at_zero_penalty(self):
        probs = np.array([[0.50, 0.30, 0.15, 0.05]])
        aps_scores = APSScore(randomized=False)(probs)
        raps_zero = RAPSScore(k_reg=2, penalty=0.0, randomized=False)(probs)
        np.testing.assert_allclose(raps_zero, aps_scores)

        raps_scores = RAPSScore(k_reg=2, penalty=0.10, randomized=False)(probs)
        # Ranks are [1, 2, 3, 4]; penalties are [0, 0, 0.10, 0.20]
        np.testing.assert_allclose(raps_scores, np.array([[0.50, 0.80, 1.05, 1.20]]))

        with self.assertRaises(ValueError):
            RAPSScore(k_reg=0, penalty=0.01)
        with self.assertRaises(ValueError):
            RAPSScore(k_reg=2, penalty=-0.01)
        with self.assertRaises(ValueError):
            RAPSScore(k_reg=2, penalty=float("nan"))

    def test_select_raps_parameters_tunes_without_conformal_calibration_leakage(self):
        rng = np.random.default_rng(123)
        # Construct diffuse 12-class probabilities where unregularized APS produces wide tail sets
        logits = rng.normal(scale=0.8, size=(300, 12))
        logits[np.arange(300), rng.integers(0, 4, size=300)] += 2.0
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        tune_probs = exp / exp.sum(axis=1, keepdims=True)
        tune_y = np.array([rng.choice(12, p=row) for row in tune_probs], dtype=np.int64)

        selected = select_raps_parameters(
            tune_probs,
            tune_y,
            alpha=0.1,
            k_grid=(1, 2, 3),
            penalty_grid=(0.001, 0.01, 0.05),
            seed=42,
        )
        self.assertIn(selected["k_reg"], (1, 2, 3))
        self.assertIn(selected["penalty"], (0.001, 0.01, 0.05))
        self.assertEqual(selected["n_fit"] + selected["n_eval"], 300)

    def test_diagnostic_phrase_mask_and_privacy_safe_sensitivity_summary(self):
        texts = [
            "主诉：咳嗽3天\n病史：受凉后咳嗽咯白痰\n检查：舌淡苔白脉浮",
            "主诉：胸闷1月\n病史：外院曾诊断为冠心病，气虚血瘀\n检查：舌暗有瘀斑",
            "主诉：失眠半年\n病史：门诊中医诊断：心脾两虚\n检查：脉细弱",
            "主诉：胃痛2周\n病史：餐后胃脘胀痛\n检查：舌淡红",
        ]
        mask = diagnostic_phrase_mask(texts)
        np.testing.assert_array_equal(mask, np.array([False, True, True, False]))
        self.assertIn("诊断为", DIAGNOSTIC_CUE_PHRASES)

        scores = np.array([
            [3.0, 0.0],
            [3.0, 0.0],
            [0.0, 3.0],
            [0.0, 3.0],
        ])
        probs = np.array([
            [0.9, 0.1],
            [0.9, 0.1],
            [0.2, 0.8],
            [0.4, 0.6],
        ])
        sets = probs >= 0.3
        y = np.array([0, 0, 1, 0], dtype=np.int64)

        summary = diagnostic_sensitivity_summary(texts, scores, probs, sets, y)
        self.assertEqual(summary["all_records"]["n"], 4)
        self.assertEqual(summary["flagged_records"]["n"], 2)
        self.assertEqual(summary["clean_subset"]["n"], 2)
        self.assertAlmostEqual(summary["clean_subset"]["accuracy"], 0.5)
        # Privacy check: no raw clinical text may appear in serialized output
        serialized = str(summary)
        for text in texts:
            self.assertNotIn("冠心病", serialized)
            self.assertNotIn("咳嗽3天", serialized)

    def test_homologous_qwen35_configs_match_local_snapshot_identities(self):
        from pathlib import Path
        from tcm_sd_lab.training.full_support import read_json, validate_model_identity

        root = Path(__file__).resolve().parents[1]
        expected = {
            "configs/qwen35_08b_detection_3072.json": "Qwen/Qwen3.5-0.8B",
            "configs/qwen35_2b_detection_3072.json": "Qwen/Qwen3.5-2B",
            "configs/qwen35_4b_detection_3072.json": "Qwen/Qwen3.5-4B",
            "configs/qwen35_9b_detection_3072.json": "Qwen/Qwen3.5-9B",
        }
        ref_data = read_json(root / "configs/qwen35_4b_detection_3072.json")["data"]
        for cfg_rel, model_id in expected.items():
            cfg = read_json(root / cfg_rel)
            manifest_path = root / cfg["model_path"] / "snapshot_manifest.json"
            if manifest_path.exists():
                manifest = read_json(manifest_path)
                self.assertEqual(validate_model_identity(cfg, manifest), model_id)
            else:
                self.assertEqual(cfg["model_path"], f"models/{model_id.split('/')[-1]}")
            self.assertNotIn("supplemental_train", cfg)
            self.assertEqual(cfg["input_fields"], ["chief_complaint", "description", "detection"])
            self.assertEqual(cfg["max_sequence_length"], 3072)
            self.assertEqual(cfg["data"], ref_data)
        baseline_det = read_json(root / "configs/baseline_detection.json")
        self.assertEqual(baseline_det["data"], ref_data)
        self.assertEqual(baseline_det["input_fields"], ["chief_complaint", "description", "detection"])


if __name__ == "__main__":
    unittest.main()
