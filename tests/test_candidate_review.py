import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CandidateReview(unittest.TestCase):
    def test_preview_only_for_pending_rows(self):
        base = ROOT / "datasets/rainydive_lens_sft.jsonl"
        with base.open(encoding="utf-8") as stream:
            row = next(json.loads(line) for line in stream if '"rainylens"' in line)
        row["messages"][1]["content"] = "Show bookmarks in the document sidebar."
        row["messages"][2]["content"] = "Баримтын хажуугийн самбарт хавчуургуудыг харуулах."
        with tempfile.TemporaryDirectory() as tmp:
            addition = Path(tmp) / "candidate.jsonl"
            out = Path(tmp) / "train.jsonl"
            cmd = [sys.executable, ROOT / "scripts/prepare_rainy_sft.py",
                   "--base", base, "--eval", ROOT / "evaluation/rainydive_lens_eval.jsonl",
                   "--add", addition]
            for review, license_id in [("pending", "MIT"), ("approved", "NOASSERTION"), ("approved", "TBD"),
                                       ("approved", " No assertion "), ("approved", "N.A."),
                                       ("approved", "not specified"), ("approved", "---")]:
                row["provenance"] = dict(source="fixture", review=review, license=license_id)
                addition.write_text(json.dumps(row) + "\n", encoding="utf-8")
                check = subprocess.run(cmd + ["--check-only"], capture_output=True, text=True)
                self.assertEqual(check.returncode, 0, check.stderr)
                self.assertEqual(json.loads(check.stdout)["pending_review"], 1)
                export = subprocess.run(cmd + ["--out", out], capture_output=True, text=True)
                self.assertIn("require review", export.stderr)
                self.assertFalse(out.exists())

            row["provenance"] = dict(source="fixture", review="approved", license="MIT")
            row["provenance"]["source"] = "unknown"
            addition.write_text(json.dumps(row) + "\n", encoding="utf-8")
            export = subprocess.run(cmd + ["--out", out], capture_output=True, text=True)
            self.assertIn("require review", export.stderr)
            self.assertFalse(out.exists())
            row["provenance"]["source"] = "fixture"
            ambiguous = json.dumps(row).replace('"review": "approved"',
                                                '"review": "pending", "review": "approved"')
            addition.write_text(ambiguous + "\n", encoding="utf-8")
            export = subprocess.run(cmd + ["--out", out], capture_output=True, text=True)
            self.assertIn("Duplicate JSON field", export.stderr)
            self.assertFalse(out.exists())
