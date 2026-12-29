import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class BatchInputs(unittest.TestCase):
    def test_incomplete_or_repeated_batch_stops_export(self):
        base = ROOT / "datasets/rainydive_lens_sft.jsonl"
        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder) / "first.jsonl"
            empty = Path(folder) / "empty.jsonl"
            output = Path(folder) / "output.jsonl"
            with base.open(encoding="utf-8") as stream:
                first.write_text(next(stream), encoding="utf-8")
            empty.touch()
            for path, reason in [(empty, "Empty training batch"), (first, "Repeated training input"),
                                 (base, "Repeated training input")]:
                with self.subTest(path=path):
                    result = subprocess.run([
                        sys.executable, ROOT / "scripts/prepare_rainy_sft.py",
                        "--base", base, "--eval", ROOT / "evaluation/rainydive_lens_eval.jsonl",
                        "--add", first, "--add", path, "--out", output,
                    ], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(reason, result.stderr)
                    self.assertFalse(output.exists())
