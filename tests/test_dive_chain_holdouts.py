"""Check every chain holdout against the committed baseline and sibling batches."""
import json
from pathlib import Path
import unittest

from scripts.build_rainydive_lens_dataset import normalize, read_jsonl, validate_dive_json

ROOT = Path(__file__).resolve().parents[1]


class ChainHoldouts(unittest.TestCase):
    def test_schema_and_isolation(self):
        primary = read_jsonl(ROOT / "evaluation/rainydive_lens_eval.jsonl")
        training = read_jsonl(ROOT / "datasets/rainydive_lens_sft.jsonl")
        for path in sorted((ROOT / "datasets").glob("rainydive_chain_sft*.jsonl")):
            training.extend(read_jsonl(path))
        prompts = {normalize(row["messages"][1]["content"]) for row in training + primary}
        ids = {row["id"] for row in primary}
        files = sorted((ROOT / "evaluation").glob("rainydive_chain_eval*.jsonl"))
        self.assertTrue(files)
        for path in files:
            rows = read_jsonl(path)
            self.assertTrue(rows, path.name)
            for row in rows:
                with self.subTest(batch=path.name, case=row["id"]):
                    self.assertEqual(row["product"], "rainydive")
                    self.assertEqual([m["role"] for m in row["messages"]], ["system", "user"])
                    key = normalize(row["messages"][1]["content"])
                    self.assertTrue(key)
                    self.assertNotIn(key, prompts)
                    self.assertNotIn(row["id"], ids)
                    prompts.add(key)
                    ids.add(row["id"])
                    expected = row["expected"]
                    self.assertFalse(validate_dive_json(json.dumps(expected)))
                    self.assertTrue(2 <= len(expected["steps"]) <= 20)
