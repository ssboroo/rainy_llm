import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class LensProvenance(unittest.TestCase):
    def test_strict_export_counts_legacy_and_missing_metadata(self):
        base = ROOT / "datasets/rainydive_lens_sft.jsonl"
        with base.open(encoding="utf-8") as stream:
            lens = [r for r in map(json.loads, stream) if r["product"] == "rainylens"]
        untagged, tagged = lens[:2]
        for row, label, translation in [(untagged, "Hide rulers", "Шугамыг нуух"),
                                         (tagged, "Hide guides", "Чиглүүлэгчийг нуух")]:
            row["messages"][1]["content"] = label + " in the layout preview."
            row["messages"][2]["content"] = "Байрлалын урьдчилсан харагдацад " + translation.lower() + "."
        tagged["provenance"] = dict(source="fixture", license="MIT", review="approved")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mixed.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in [untagged, tagged]), encoding="utf-8")
            cmd = [sys.executable, ROOT / "scripts/prepare_rainy_sft.py", "--base", base,
                   "--eval", ROOT / "evaluation/rainydive_lens_eval.jsonl", "--add", path]
            check = subprocess.run(cmd + ["--check-only"], text=True, capture_output=True)
            self.assertEqual(check.returncode, 0, check.stderr)
            self.assertEqual(json.loads(check.stdout)["lens_without_provenance"], len(lens) + 1)
            out = Path(tmp) / "export.jsonl"
            for flags in ([], ["--strict-lens-provenance"]):
                export = subprocess.run(cmd + flags + ["--out", out], text=True, capture_output=True)
                count = len(lens) + 1 if flags else 1
                self.assertIn(f"{count} rows require review", export.stderr)
                self.assertFalse(out.exists())
