import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ReviewLocations(unittest.TestCase):
    def test_physical_lines_and_reasons_without_content(self):
        base = ROOT / "datasets/rainydive_lens_sft.jsonl"
        with base.open(encoding="utf-8") as stream:
            row = next(r for r in map(json.loads, stream) if r["product"] == "rainylens")
        row["messages"][1]["content"] = "Keep annotations on the layout grid."
        row["messages"][2]["content"] = "Байрлалын торон дээрх тайлбарыг хадгална уу."
        row["provenance"] = dict(source="fixture", review="pending", license="NOASSERTION")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "candidate.jsonl"
            path.write_text("\n  \n" + json.dumps(row) + "\n", encoding="utf-8")
            cmd = [sys.executable, ROOT / "scripts/prepare_rainy_sft.py", "--base", base,
                   "--add", path, "--eval", ROOT / "evaluation/rainydive_lens_eval.jsonl",
                   "--check-only", "--strict-lens-provenance", "--review-locations"]
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            items = report["review_locations"]
            self.assertEqual(len(items), report["pending_review"])
            self.assertEqual(items[0]["reasons"], ["missing_provenance"])
            self.assertEqual(items[-1], {"path": str(path), "line": 3, "product": "rainylens",
                                         "reasons": ["review", "license"]})
            self.assertNotIn("Keep annotations", result.stdout)
