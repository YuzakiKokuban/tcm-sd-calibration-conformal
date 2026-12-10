import unittest

from tcm_sd_lab.data.tricm import (
    candidate_record, duplicate_exclusions, exact_reference, history_flags, near_matches, reviewed_label,
)


class TricmPreparationTests(unittest.TestCase):
    labels = ('气虚证', '气虚血瘀证', '肝郁气滞证', '不寐证')

    def test_accepts_only_complete_single_reference(self):
        self.assertEqual(exact_reference('头痛，气虚血瘀证', self.labels), '气虚血瘀证')
        self.assertEqual(exact_reference(' 气虚证 ', self.labels), '气虚证')
        for value in ('头痛，气虚血瘀证兼肝郁气滞证', '头痛，气虚证，肝郁气滞证',
                      '头痛，气虚证，湿热证', '痹证，气虚证', '头痛（疑似气虚证）',
                      '头痛，气虚证？', '气虚证、其他', '头痛，疑似气虚证', '气虚型', ''):
            with self.subTest(value=value):
                self.assertIsNone(exact_reference(value, self.labels))

    def test_no_suffix_syndrome_cannot_be_treated_as_disease(self):
        self.assertIsNone(exact_reference('气虚，肝郁气滞证', self.labels))
        self.assertIsNone(exact_reference('头痛（气虚），肝郁气滞证', self.labels))

    def test_delimited_contact_numbers_are_quarantined(self):
        for value in ('电话138-0013-8000', '联系：138 0013 8000', '手机：１３８－００１３－８０００'):
            with self.subTest(value=value):
                self.assertIn('contact_or_identity_marker', history_flags(value, self.labels))

    def test_screens_answer_and_postdiagnostic_information_without_rewriting(self):
        for value in ('辨证为气虚证', '证属气虚', '诊断明确', '针刺后好转',
                      '已治愈', '选穴足三里', '符合气虚血瘀的表现', '分析：肝郁气滞证'):
            with self.subTest(value=value):
                self.assertTrue(history_flags(value, self.labels))
        self.assertEqual(history_flags('乏力，纳差，舌淡苔白，脉细弱。', self.labels), [])
        self.assertIn('contact_or_identity_marker', history_flags('电话13800138000', self.labels))
        self.assertIn('empty_history', history_flags('  ', self.labels))

    def test_normalized_duplicate_diagnoses_conflict_as_whole_group(self):
        rows = [
            {'medical_history': '头痛， 脉弦。', 'tcm_diagnosis': '头痛，气虚证'},
            {'medical_history': '头痛,脉弦', 'tcm_diagnosis': '头痛，气虚证'},
            {'medical_history': '乏力', 'tcm_diagnosis': '气虚证'},
            {'medical_history': '乏力。', 'tcm_diagnosis': '气虚血瘀证'},
        ]
        result = duplicate_exclusions(rows)
        self.assertNotIn(0, result)
        self.assertEqual(result[1], 'duplicate_history')
        self.assertEqual(result[2], 'conflicting_history_diagnoses')
        self.assertEqual(result[3], 'conflicting_history_diagnoses')

    def test_near_match_excludes_exact_and_changed_punctuation(self):
        query = ['头痛三天，伴头晕，舌淡苔白，脉细弱', '咳嗽痰黄反复发热']
        references = ['头痛三天伴头晕舌淡苔白脉细弱', '下肢红肿疼痛']
        result = near_matches(query, references, threshold=.8)
        self.assertIn(0, result)
        self.assertNotIn(1, result)
        self.assertGreater(result[0]['similarity'], .99)
        self.assertEqual(near_matches([], references), {})

    def test_near_match_can_ignore_own_reference_without_ignoring_others(self):
        texts = ['头痛三天，伴头晕，舌淡苔白，脉细弱', '头痛三天，伴头晕，舌淡苔白，脉细弱。', '咳嗽痰黄反复发热']
        result = near_matches(texts, texts, threshold=.8, self_reference=[0, 1, 2])
        self.assertEqual(set(result), {0, 1})
        self.assertNotEqual(result[0]['reference_index'], 0)

    def test_reviewed_label_accepts_single_bare_syndrome_stem(self):
        self.assertEqual(reviewed_label('头痛，气虚', self.labels, []), '气虚证')
        self.assertEqual(reviewed_label('气虚', self.labels, []), '气虚证')

    def test_reviewed_label_rejects_ambiguous_bare_terms(self):
        for value in ('头痛，气虚、肝郁气滞', '气虚、气虚血瘀', '气虚、湿热证'):
            with self.subTest(value=value):
                self.assertIsNone(reviewed_label(value, self.labels, []))

    def test_reviewed_label_accepts_one_exact_label_with_disease_context(self):
        self.assertEqual(reviewed_label('头痛，多梦，气虚证', self.labels, []), '气虚证')
        self.assertEqual(reviewed_label('高血压病2级，不寐证', self.labels, []), '不寐证')

    def test_reviewed_label_accepts_repeated_same_label_stem_only(self):
        self.assertEqual(reviewed_label('气虚证，气虚', self.labels, []), '气虚证')

    def test_reviewed_label_rejects_second_syndrome_or_other_stem(self):
        for value in ('头痛，不寐证，湿热证', '头痛，不寐证，肝郁气滞',
                      '头痛，不寐证，气虚血瘀', '头痛，不寐证，疑似气虚',
                      '头痛，不寐证，待查', '头痛，不寐证，兼气虚'):
            with self.subTest(value=value):
                self.assertIsNone(reviewed_label(value, self.labels, []))

    def test_reviewed_label_rejects_any_risk_flag(self):
        for flags in (['diagnostic_wording'], ['treatment_or_outcome_wording'],
                      ['contact_or_identity_marker'], ['duplicate_history'], ['possible_internal_near_duplicate']):
            with self.subTest(flags=flags):
                self.assertIsNone(reviewed_label('头痛，气虚', self.labels, flags))
                self.assertIsNone(reviewed_label('头痛，不寐证', self.labels, flags))

    def test_candidate_does_not_invent_field_splits_or_copy_treatment(self):
        row = {'index': 'engineering-fixture', 'medical_history': '乏力，舌淡，脉细。',
               'tcm_diagnosis': '气虚证', 'acupoint_prescription': '不能输入的处方',
               'method': '不能输入的治疗', 'treatment_reasoning': '不能输入的推理'}
        result = candidate_record(row, '气虚证', self.labels, 'revision', 2)
        self.assertEqual(result['label'], 0)
        self.assertEqual(result['role'], 'candidate_pending_review')
        self.assertEqual(result['description'], row['medical_history'])
        self.assertEqual(result['chief_complaint'], '')
        self.assertEqual(result['detection'], '')
        self.assertNotIn('不能输入', result['text'])
        self.assertNotIn('气虚证', result['text'])
        self.assertNotIn('engineering-fixture', result['id'])
        self.assertTrue(result['text'].startswith('主诉：未提供\n病史：'))


if __name__ == '__main__':
    unittest.main()
