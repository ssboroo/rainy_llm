import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class ArrowShortcuts(unittest.TestCase):
    def test_reversed(self):
        self.assertFalse(same_fields("Press Alt+←", "Alt+→ дарна уу"))

    def test_lost_modifier(self):
        self.assertFalse(same_fields("Ctrl+Shift+↓", "Ctrl+↓"))

    def test_removed(self):
        self.assertFalse(same_fields("Press Win+↑", "Дарна уу"))

    def test_reordered(self):
        self.assertTrue(same_fields("Alt+← or Alt+→", "Alt+→ эсвэл Alt+←"))
