import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class MacShortcuts(unittest.TestCase):
    def test_changed_key(self):
        self.assertFalse(same_fields("Save with ⌘S", "⌘P дарж хадгална уу"))

    def test_missing_shift(self):
        self.assertFalse(same_fields("Press ⇧⌘Z", "⌘Z дарна уу"))

    def test_arrow(self):
        self.assertFalse(same_fields("Press ⌥←", "⌥→ дарна уу"))

    def test_reorder(self):
        self.assertTrue(same_fields("⌘S or ⌃F12", "⌃F12 эсвэл ⌘S"))
