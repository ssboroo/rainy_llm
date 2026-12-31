import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class FormattedMeasures(unittest.TestCase):
    def test_printf_unit_swap(self):
        self.assertFalse(same_fields("%.2f kg, %d g", "%.2f g, %d kg"))

    def test_named_unit_swap(self):
        self.assertFalse(same_fields("{x:.1f} km, {y:.1f} m", "{x:.1f} m, {y:.1f} km"))

    def test_double_brace_swap(self):
        self.assertFalse(same_fields("{{a}} GB, {{b}} MB", "{{b}} GB, {{a}} MB"))

    def test_reordered_pairs(self):
        self.assertTrue(same_fields("{x:.1f} km, {y:.1f} m", "{y:.1f} m, {x:.1f} km"))
