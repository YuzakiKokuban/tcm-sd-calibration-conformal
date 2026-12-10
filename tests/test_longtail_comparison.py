import unittest

import numpy as np

from experiments.classifier.compare_longtail import stratum_differences, validate_pair


class LongtailComparisonTests(unittest.TestCase):
    def test_rejects_different_loss_or_noncontrol_coordinate(self):
        base = {'policy': 'cross_entropy', 'train_counts': [2, 4], 'labels': ['a', 'b'],
                'encoded_order_sha256': {'train': 'same', 'validation': 'same'}}
        self.assertEqual(validate_pair(base, {**base, 'policy': 'capped_inverse_sqrt'}, {'x': 1}, {'x': 1}, {'r': 1}, {'r': 1})['n_classes'], 2)
        with self.assertRaises(ValueError):
            validate_pair(base, base, {'x': 1}, {'x': 1}, {'r': 1}, {'r': 1})
        with self.assertRaises(ValueError):
            validate_pair(base, {**base, 'policy': 'capped_inverse_sqrt'}, {'x': 1}, {'x': 2}, {'r': 1}, {'r': 1})

    def test_frequency_stratum_difference_is_weighted_minus_control(self):
        control = {'frequency_strata': [
            {'name': '1-20', 'n': 10, 'accuracy': .3},
            {'name': '21-100', 'n': 20, 'accuracy': .4},
        ]}
        weighted = {'frequency_strata': [
            {'name': '1-20', 'n': 10, 'accuracy': .5},
            {'name': '21-100', 'n': 20, 'accuracy': .35},
        ]}
        result = stratum_differences(control, weighted)
        self.assertAlmostEqual(result[0]['accuracy_difference'], .2)
        self.assertAlmostEqual(result[1]['accuracy_difference'], -.05)
        self.assertEqual(result[0]['n'], 10)

    def test_frequency_strata_must_align(self):
        with self.assertRaises(ValueError):
            stratum_differences({'frequency_strata': [{'name': 'a', 'n': 1, 'accuracy': 1}]},
                                {'frequency_strata': [{'name': 'b', 'n': 1, 'accuracy': 1}]})


if __name__ == '__main__':
    unittest.main()
