import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class CellReferences(unittest.TestCase):
    def test_column_change(self):
        self.assertFalse(same_fields("Select A7", "B7 нүдийг сонгоно уу"))

    def test_absolute_reference(self):
        self.assertFalse(same_fields("Use $B$2", "B2 ашиглана уу"))

    def test_range_swap(self):
        self.assertFalse(same_fields("A1:B2 and C3:D4", "A1:D4 ба C3:B2"))

    def test_reorder(self):
        self.assertTrue(same_fields("A1:B2 or $C$3", "$C$3 эсвэл A1:B2"))
