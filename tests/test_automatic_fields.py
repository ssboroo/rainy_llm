import unittest
import sys
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class AutomaticFields(unittest.TestCase):
    def test_precision_swap(self):
        self.assertFalse(same_fields("{} costs {:.2f}", "{:.2f} үнэтэй {}"))

    def test_conversion_swap(self):
        self.assertFalse(same_fields("{!r} to {!s}", "{!s} рүү {!r}"))

    def test_indexed_reorder(self):
        self.assertTrue(same_fields("{0} costs {1:.2f}", "{1:.2f} үнэтэй {0}"))

    def test_preserved(self):
        self.assertTrue(same_fields("{} costs {:.2f}", "{} үнэ {:.2f}"))
