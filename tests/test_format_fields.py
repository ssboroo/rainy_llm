import unittest
import sys
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class FormatFields(unittest.TestCase):
    def test_empty(self):
        self.assertFalse(same_fields("Open {}", "Нээх"))

    def test_named_precision(self):
        self.assertFalse(same_fields("{price:.2f}", "{total:.2f}"))

    def test_conversion(self):
        self.assertFalse(same_fields("{name!r}", "{name!s}"))

    def test_reorder_named(self):
        self.assertTrue(same_fields("{name!r} costs {price:.2f}", "{price:.2f} үнэтэй {name!r}"))
