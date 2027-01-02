"""Regression checks for original Excel UI translations in batch 03."""
from collections import Counter
import json
from pathlib import Path
import re
import unittest

DATA = Path(__file__).resolve().parents[1] / "datasets/rainydive_lens_expansion_03.jsonl"
TOKEN = re.compile(r"\{\w+\}|Ctrl\+\w+|\b(?:CSV|PDF)\b")
TERMS = {"workbook": "ажлын дэвт", "worksheet": "ажлын хууд",
         "cell": "нүд", "formula": "томьёо", "row": "мөр", "column": "баган"}


def valid(source, target):
    if Counter(TOKEN.findall(source)) != Counter(TOKEN.findall(target)):
        return False
    return all(stem in target.casefold() for term, stem in TERMS.items()
               if re.search(rf"\b{term}s?\b", source, re.I))


class ExcelPairs(unittest.TestCase):
    def test_batch(self):
        seen = set()
        for line in DATA.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            self.assertEqual((row["product"], row["category"]), ("rainylens", "Excel"))
            _, user, assistant = row["messages"]
            source = user["content"]
            self.assertTrue(valid(source, assistant["content"]), source)
            self.assertNotIn(source.casefold(), seen)
            seen.add(source.casefold())
        self.assertGreaterEqual(len(seen), 16)

    def test_corruptions(self):
        for source, target in [("Cell {0}", "{0} мөр"), ("CSV", "PDF"),
                               ("Ctrl+Enter", "Ctrl+E"), ("{0} {0}", "{0}")]:
            self.assertFalse(valid(source, target))
