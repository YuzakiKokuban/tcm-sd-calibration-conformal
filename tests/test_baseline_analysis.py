import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

from tcm_sd_lab.data.classification import development_group_map, prediction_identity
from tcm_sd_lab.baselines.linear import fit_baselines, class_scores
from tcm_sd_lab.evaluation.metrics import error_analysis, macro_f1_from_counts
from tcm_sd_lab.statistics.inference import paired_model_comparison


class BaselineAnalysisTests(unittest.TestCase):
    def test_group_map_connects_patient_and_normalized_history_without_raw_ids(self):
        rows = [
            {'user_id': 'A', 'chief_complaint': 'x', 'description': 'one'},
            {'user_id': 'A', 'chief_complaint': 'different', 'description': 'two'},
            {'user_id': 'B', 'chief_complaint': ' X ', 'description': 'ONE'},
            {'user_id': 'C', 'chief_complaint': 'other', 'description': 'three'},
            {'user_id': '', 'chief_complaint': '', 'description': ''},
            {'user_id': '', 'chief_complaint': '', 'description': ''},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / 'data.zip'
            with ZipFile(archive, 'w') as z:
                z.writestr('train.json', '\n'.join(json.dumps(row) for row in rows))
            groups = development_group_map(archive)
        values = [groups[('train.json', i)] for i in range(1, 7)]
        self.assertEqual(values[0], values[1])
        self.assertEqual(values[0], values[2])
        self.assertNotEqual(values[0], values[3])
        self.assertNotEqual(values[4], values[5])
        self.assertTrue(all(isinstance(value, int) for value in values))

    def test_prediction_identity_rejects_permuted_rows(self):
        records = [
            {'source_member': 'train.json', 'source_line': 2, 'label': 0},
            {'source_member': 'dev.json', 'source_line': 1, 'label': 1},
        ]
        identity = prediction_identity(records)
        self.assertEqual(len(identity['source_order_sha256']), 64)
        self.assertEqual(len(identity['y_sha256']), 64)
        self.assertNotEqual(identity, prediction_identity(records[::-1]))
        self.assertNotIn('source_member', json.dumps(identity))

    def test_macro_f1_and_error_strata_match_hand_counts(self):
        y = np.array([0, 0, 1, 2, 2, 2])
        predicted = np.array([0, 1, 1, 2, 1, 1])
        counts = np.bincount(y * 3 + predicted, minlength=9).reshape(3, 3)
        self.assertAlmostEqual(macro_f1_from_counts(counts), (2 / 3 + .4 + .5) / 3)
        result = error_analysis(y, predicted, np.array([10, 50, 200]), ('A', 'B', 'C'), bins=(20, 100))
        self.assertEqual(result['frequency_strata'][0]['accuracy'], .5)
        self.assertEqual(result['frequency_strata'][1]['accuracy'], 1.)
        self.assertAlmostEqual(result['frequency_strata'][2]['accuracy'], 1 / 3)
        self.assertEqual(result['confusion_pairs'][0], {'true_label': 'C', 'predicted_label': 'B', 'count': 2})
        self.assertEqual(result['per_class'][0]['support'], 2)
        self.assertAlmostEqual(result['per_class'][0]['recall'], .5)
    def test_paired_comparison_uses_candidate_minus_reference(self):
        y = np.array([0, 0, 1, 2, 2, 2])
        candidate_scores = np.array([[0, 1, 1, 2, 1, 1][i] == np.arange(3) for i in range(6)], dtype=float)
        reference_scores = np.eye(3)[y]
        candidate_probs = np.full((6, 3), .25)
        candidate_probs[np.arange(6), y] = .5
        reference_probs = np.eye(3)[y]
        result = paired_model_comparison(y, candidate_scores, candidate_probs, reference_scores, reference_probs,
                                         np.array([0, 0, 1, 2, 3, 4]), repetitions=20, seed=2026)
        self.assertAlmostEqual(result['accuracy']['point'], -.5)
        self.assertAlmostEqual(result['macro_f1']['point'], (2 / 3 + .4 + .5) / 3 - 1)
        self.assertAlmostEqual(result['nll']['point'], np.log(2))
        self.assertEqual(result['nll']['repetitions'], 20)
    def test_resource_baselines_use_float32_primal_svm_and_sgd_logistic(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        train = ['甲 反复 乏力', '甲 食少 腹胀', '乙 口干 心烦', '乙 舌红 脉数'] * 3
        y = np.array([0, 0, 1, 1] * 3)
        validation = ['甲 乏力 腹胀', '乙 口干 舌红']
        with patch('tcm_sd_lab.baselines.linear.psutil.virtual_memory', return_value=SimpleNamespace(available=8 * 2**30)):
            vectorizer, models, selection = fit_baselines(train, y, validation, np.array([0, 1]),
                regularization=[.1, 1.], sgd_alpha=[1e-4, 1e-3], seed=42)
        self.assertEqual(vectorizer.dtype, np.float32)
        self.assertFalse(models['svm'].get_params()['dual'])
        self.assertEqual(models['logistic'].get_params()['loss'], 'log_loss')
        self.assertIn('selected_alpha', selection['logistic'])
        self.assertIn('selected_c', selection['svm'])
        self.assertEqual(class_scores(models['svm'], vectorizer.transform(validation), 'svm').shape, (2, 2))
        with patch('tcm_sd_lab.baselines.linear.psutil.virtual_memory', return_value=SimpleNamespace(available=2**30)):
            with self.assertRaises(MemoryError):
                fit_baselines(train, y, validation, np.array([0, 1]), regularization=[1.], sgd_alpha=[1e-4], seed=42)

    def test_multicore_fit_baselines_matches_single_core_multiclass_scores_and_serialization(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import joblib

        train = [
            '甲 乏力 气短 食少', '甲 倦怠 腹胀 便溏',
            '乙 口干 咽燥 盗汗', '乙 五心烦热 舌红 少苔',
            '丙 胸闷 刺痛 舌暗', '丙 瘀斑 脉涩 固定痛',
            '丁 头重 胸闷 苔腻', '丁 痰多 困重 脉滑',
        ] * 4
        y = np.array([0, 0, 1, 1, 2, 2, 3, 3] * 4)
        val = ['甲 乏力 便溏', '乙 盗汗 舌红', '丙 刺痛 瘀斑', '丁 苔腻 脉滑']
        val_y = np.array([0, 1, 2, 3])

        with patch('tcm_sd_lab.baselines.linear.psutil.virtual_memory', return_value=SimpleNamespace(available=8 * 2**30)):
            vec1, m1, sel1 = fit_baselines(train, y, val, val_y, regularization=[0.1, 1.0], sgd_alpha=[1e-4], seed=42, n_jobs=1)
            vec4, m4, sel4 = fit_baselines(train, y, val, val_y, regularization=[0.1, 1.0], sgd_alpha=[1e-4], seed=42, n_jobs=4)

        self.assertEqual(m4['logistic'].get_params()['n_jobs'], 4)
        self.assertFalse(m4['svm'].get_params()['dual'])
        self.assertEqual(sel1, sel4)
        X_val1 = vec1.transform(val)
        X_val4 = vec4.transform(val)
        np.testing.assert_allclose(class_scores(m1['svm'], X_val1, 'svm'), class_scores(m4['svm'], X_val4, 'svm'), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(class_scores(m1['logistic'], X_val1, 'logistic'), class_scores(m4['logistic'], X_val4, 'logistic'), rtol=1e-4, atol=1e-4)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'm.joblib'
            joblib.dump(m4, p)
            reloaded = joblib.load(p)
            np.testing.assert_allclose(class_scores(reloaded['svm'], X_val4, 'svm'), class_scores(m4['svm'], X_val4, 'svm'))


if __name__ == '__main__':
    unittest.main()
