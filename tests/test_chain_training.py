import json
from pathlib import Path
import unittest

from scripts.build_rainydive_lens_dataset import normalize, read_jsonl, validate_dive_json

ROOT = Path(__file__).resolve().parents[1]


class ChainTraining(unittest.TestCase):
    def test_training_chains(self):
        base = read_jsonl(ROOT / "datasets/rainydive_lens_sft.jsonl")
        cases = read_jsonl(ROOT / "evaluation/rainydive_lens_eval.jsonl")
        for path in (ROOT / "evaluation").glob("rainydive_chain_eval*.jsonl"):
            cases.extend(read_jsonl(path))
        seen = {normalize(r["messages"][1]["content"]) for r in base + cases}
        files = sorted((ROOT / "datasets").glob("rainydive_chain_sft*.jsonl"))
        self.assertTrue(files)
        for path in files:
            rows = read_jsonl(path)
            self.assertTrue(rows)
            for row in rows:
                system, user, answer = row["messages"]
                self.assertEqual(row["product"], "rainydive")
                self.assertEqual([system["role"], user["role"], answer["role"]],
                                 ["system", "user", "assistant"])
                key = normalize(user["content"])
                self.assertTrue(key)
                self.assertNotIn(key, seen)
                seen.add(key)
                self.assertFalse(validate_dive_json(answer["content"]))
                self.assertTrue(2 <= len(json.loads(answer["content"])["steps"]) <= 20)
