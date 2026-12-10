import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments' / 'train_small'))
from pilot_data import build_tokens, load_role


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, **kwargs):
        return ''.join(map(chr, ids))

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        result = ''.join(m['role'] + ':' + m['content'] + '|' for m in messages)
        return result + ('assistant:' if add_generation_prompt else '')


class PilotDataTests(unittest.TestCase):
    def test_long_input_preserves_entire_answer_and_masks_prompt(self):
        result = build_tokens(CharacterTokenizer(), 'x' * 1000, 'LABEL', 100)
        self.assertLessEqual(len(result['input_ids']), 100)
        self.assertGreater(result['prompt_length'], 0)
        answer = result['input_ids'][result['prompt_length']:]
        self.assertEqual(''.join(map(chr, answer)), 'LABEL|')
        self.assertTrue(result['truncated'])

    def test_cannot_silently_truncate_answer(self):
        with self.assertRaises(ValueError):
            build_tokens(CharacterTokenizer(), 'x', 'LABEL' * 50, 30)

    def test_frozen_role_selection_and_version_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            with ZipFile(p / 'data.zip', 'w') as z:
                z.writestr('train.json', '\n'.join(json.dumps({'chief_complaint':str(i), 'description':'input', 'norm_syndrome':'A'}) for i in range(3)))
            plan = p / 'plan.jsonl'
            plan.write_text('\n'.join(json.dumps({'source_member':'train.json', 'source_line':i+1, 'role':role}) for i,role in enumerate(['train','validation','quarantined'])))
            sha = hashlib.sha256(plan.read_bytes()).hexdigest()
            rows = load_role(p/'data.zip', plan, sha, 'train', 10, 42)
            self.assertEqual(len(rows), 1)
            self.assertIn('0', rows[0]['text'])
            self.assertNotIn('target', rows[0]['text'])
            with self.assertRaises(ValueError):
                load_role(p/'data.zip', plan, 'wrong', 'train', 10, 42)
            with self.assertRaises(ValueError):
                load_role(p/'data.zip', plan, sha, 'quarantined', 10, 42)


if __name__ == '__main__':
    unittest.main()
