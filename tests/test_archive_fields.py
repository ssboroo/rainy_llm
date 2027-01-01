import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class ArchiveFields(unittest.TestCase):
    def test_suffix(self):
        self.assertFalse(same_fields("Open .7z", ".7x нээх"))

    def test_filter(self):
        self.assertFalse(same_fields("Archives (*.7z)", "Архив (.7z)"))

    def test_binding(self):
        self.assertFalse(same_fields("{a}.7z and {b}", "{a} ба {b}.7z"))

    def test_reorder(self):
        self.assertTrue(same_fields("*.7z or *.zip", "*.zip эсвэл *.7z"))
