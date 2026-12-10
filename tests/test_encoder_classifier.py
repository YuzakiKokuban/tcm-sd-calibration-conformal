import json
from pathlib import Path
import tempfile
import unittest

import torch

from tcm_sd_lab.models.encoder_classifier import (
    chunk_token_ids,
    collate_chunked_records,
    pool_window_hidden,
    seal_encoder_bundle,
    verify_encoder_bundle,
)


class EncoderClassifierTests(unittest.TestCase):
    def test_chunk_token_ids_short_and_long_zero_truncation(self):
        short = chunk_token_ids([10, 11, 12], cls_id=101, sep_id=102, window_size=8, stride=4)
        self.assertEqual(short, [[101, 10, 11, 12, 102]])

        raw = list(range(10, 25))  # 15 tokens, body_cap=6, stride=4
        wins = chunk_token_ids(raw, cls_id=101, sep_id=102, window_size=8, stride=4)
        self.assertGreater(len(wins), 1)
        for w in wins:
            self.assertEqual(w[0], 101)
            self.assertEqual(w[-1], 102)
            self.assertLessEqual(len(w), 8)
        covered = set()
        for w in wins:
            covered.update(w[1:-1])
        self.assertEqual(covered, set(raw))
        self.assertEqual(wins[-1][-2], raw[-1])

    def test_collate_and_pool_window_hidden(self):
        records = [
            {"windows": [[101, 5, 6, 102]]},
            {"windows": [[101, 7, 8, 9, 102], [101, 9, 10, 102]]},
        ]
        batch = collate_chunked_records(records, pad_id=0, device="cpu")
        self.assertEqual(batch["input_ids"].shape, (3, 5))
        self.assertEqual(batch["window_counts"], [1, 2])
        # Build deterministic hidden states: window 0 = 1.0, window 1 = 2.0, window 2 = 4.0
        hidden = torch.zeros((3, 5, 2), dtype=torch.float32)
        hidden[0, :4, :] = 1.0
        hidden[1, :5, :] = 2.0
        hidden[2, :4, :] = 4.0
        # Put junk on padding positions to verify mask excludes padding
        hidden[0, 4, :] = 999.0
        hidden[2, 4, :] = -999.0
        pooled = pool_window_hidden(hidden, batch["attention_mask"], batch["window_counts"])
        self.assertEqual(pooled.shape, (2, 2))
        self.assertTrue(torch.allclose(pooled[0], torch.tensor([1.0, 1.0])))
        self.assertTrue(torch.allclose(pooled[1], torch.tensor([3.0, 3.0])))

    def test_seal_and_verify_encoder_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "bundle"
            (root / "encoder").mkdir(parents=True)
            for rel in (
                "head.safetensors",
                "labels.json",
                "postprocessors.json",
                "inference_config.json",
                "encoder/model.safetensors",
            ):
                (root / rel).write_bytes(b"ok")
            seal_encoder_bundle(root)
            verify_encoder_bundle(root)
            # Tamper should fail
            (root / "head.safetensors").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                verify_encoder_bundle(root)


if __name__ == "__main__":
    unittest.main()
