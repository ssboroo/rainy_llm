import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class PercentageFields(unittest.TestCase):
    def test_missing_percent(self):
        self.assertFalse(same_fields("Progress {done}%", "Явц {done}"))

    def test_moved_percent(self):
        self.assertFalse(same_fields("{done}% of {total}", "{total}% нь {done}"))

    def test_printf_percent(self):
        self.assertFalse(same_fields("%.1f%% of %d", "%.1f нь %d%%"))

    def test_reorder(self):
        self.assertTrue(same_fields("{done}% of {total}", "{total} утгын {done}%"))
