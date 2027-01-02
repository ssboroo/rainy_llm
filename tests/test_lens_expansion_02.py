"""Check original Lens UI pairs before staging for training."""
import json
import re
import unittest
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "datasets/rainydive_lens_expansion_02.jsonl"
TOKEN = re.compile(r"\{\w+\}|%%|%(?:\.\d+)?[sdf]|(?:Ctrl|Cmd|Shift|Alt)(?:\+\w+)+|\bPDF\b")


def tokens(text):
    return Counter(TOKEN.findall(text))


class LensExpansionTest(unittest.TestCase):
    def test_pairs(self):
        seen = set()
        for line in DATA.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            self.assertEqual(row["product"], "rainylens")
            system, user, assistant = row["messages"]
            self.assertEqual([m["role"] for m in (system, user, assistant)],
                             ["system", "user", "assistant"])
            source, target = user["content"], assistant["content"]
            key = " ".join(source.casefold().split())
            self.assertTrue(key)
            self.assertNotIn(key, seen)
            seen.add(key)
            self.assertRegex(target, "[А-Яа-яӨөҮү]")
            self.assertEqual(tokens(source), tokens(target), source)
        self.assertGreaterEqual(len(seen), 12)

    def test_corruption(self):
        for original, changed in [("{0} {0}", "{0}"), ("%.1f%%", "%.1f%"),
                                  ("Ctrl+J", "Ctrl+D"), ("PDF", "pdf")]:
            self.assertNotEqual(tokens(original), tokens(changed))


if __name__ == "__main__":
    unittest.main()
