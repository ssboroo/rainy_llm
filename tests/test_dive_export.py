import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class DiveExport(unittest.TestCase):
    def test_product_boundary_and_pending_dive(self):
        source = ROOT / "datasets/rainydive_lens_sft.jsonl"
        rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
        dive = next(r for r in rows if r["product"] == "rainydive")
        lens = next(r for r in rows if r["product"] == "rainylens")
        rows.remove(dive)
        rows.remove(lens)
        pending = dict(review="pending", source="fixture", license="NOASSERTION")
        lens["provenance"] = pending
        with tempfile.TemporaryDirectory() as tmp:
            base, add, out = [Path(tmp) / name for name in ("base", "add", "out")]
            base.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            cmd = [sys.executable, ROOT / "scripts/prepare_rainy_sft.py", "--base", base,
                   "--add", add, "--eval", ROOT / "evaluation/rainydive_lens_eval.jsonl",
                   "--strict-lens-provenance", "--out", out]
            for blocked in (True, False):
                candidate = dict(dive, provenance=pending) if blocked else dive
                add.write_text(json.dumps(candidate) + "\n" + json.dumps(lens) + "\n", encoding="utf-8")
                result = subprocess.run(cmd + ["--dive-only"], capture_output=True, text=True)
                if blocked:
                    self.assertIn("1 rows require review", result.stderr)
                    self.assertFalse(out.exists())
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    exported = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
                    self.assertEqual(exported, [r for r in rows if r["product"] == "rainydive"] + [dive])
                    self.assertEqual(json.loads(result.stdout)["exported_rows"], len(exported))
