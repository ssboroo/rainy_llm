import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "datasets/rainydive_lens_sft.jsonl"
EVAL = ROOT / "evaluation/rainydive_lens_eval.jsonl"


class PrepareRainySftTests(unittest.TestCase):
    def test_merges_valid_addition_and_rejects_held_out_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            addition = work / "addition.jsonl"
            output = work / "merged.jsonl"
            extra_eval = work / "extra_eval.jsonl"
            with BASE.open(encoding="utf-8") as source:
                row = json.loads(next(source))
            row["messages"][1]["content"] = "Утга нь тодорхойгүй байна аа, хө, нээрээ тэрийг л дээ."
            addition.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            command = [
                sys.executable, str(ROOT / "scripts/prepare_rainy_sft.py"),
                "--base", str(BASE), "--add", str(addition),
                "--eval", str(EVAL), "--out", str(output),
            ]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["additions"], 1)
            with output.open(encoding="utf-8") as merged:
                for line in merged:
                    last = json.loads(line)
            self.assertEqual(last, row)

            output.unlink()
            row["id"] = "held-out-collision"
            row["messages"] = row["messages"][:2]
            row["messages"][1]["content"] = row["messages"][1]["content"].upper()
            extra_eval.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            result = subprocess.run(
                command + ["--extra-eval", str(extra_eval)], capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("held-out-collision", result.stderr)
            self.assertFalse(output.exists())

            with EVAL.open(encoding="utf-8") as source:
                first, second = json.loads(next(source)), json.loads(next(source))
            for field in ("id", "messages"):
                candidate = dict(second, id="extra-unique", messages=row["messages"])
                candidate["messages"][1]["content"] = "Тусдаа сорилын өвөрмөц өгүүлбэр."
                candidate[field] = first[field]
                extra_eval.write_text(json.dumps(candidate) + "\n", encoding="utf-8")
                result = subprocess.run(command + ["--extra-eval", str(extra_eval)],
                                        capture_output=True, text=True)
                self.assertIn("Duplicate held-out", result.stderr)
                self.assertFalse(output.exists())

            candidate["id"] = "invalid-volume"
            candidate["product"] = "rainydive"
            candidate["messages"] = row["messages"]
            candidate["expected"] = {"action": "set_volume", "params": {"level": 101}}
            extra_eval.write_text(json.dumps(candidate) + "\n", encoding="utf-8")
            result = subprocess.run(command + ["--extra-eval", str(extra_eval)],
                                    capture_output=True, text=True)
            self.assertIn("Invalid held-out command", result.stderr)
            self.assertFalse(output.exists())
