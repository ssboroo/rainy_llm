import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class StrictChainEval(unittest.TestCase):
    def test_changed_volume_still_overlaps(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            base = ROOT / "datasets/rainydive_lens_sft.jsonl"
            with base.open(encoding="utf-8") as source:
                row = json.loads(next(source))
            plan = {"steps": [{"action": "mute", "params": {}},
                              {"action": "set_volume", "params": {"level": 37}}]}
            row["messages"][1]["content"] = "Дууг хаагаад түвшнийг 37 болгоорой."
            row["messages"][2]["content"] = json.dumps(plan)
            (work / "add").write_text(json.dumps(row), encoding="utf-8")
            plan["steps"][1]["params"]["level"] = 83
            case = {"id": "volume-case", "product": "rainydive", "expected": plan,
                    "messages": [row["messages"][0], {"role": "user", "content": "Дуу хаа, дараа нь 83 болго."}]}
            (work / "extra").write_text(json.dumps(case), encoding="utf-8")
            cmd = [sys.executable, ROOT / "scripts/prepare_rainy_sft.py", "--base", base,
                   "--eval", ROOT / "evaluation/rainydive_lens_eval.jsonl", "--add", work / "add",
                   "--extra-eval", work / "extra", "--out", work / "out", "--strict-chain-eval"]
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Training action sequence", result.stderr)
            self.assertFalse((work / "out").exists())
