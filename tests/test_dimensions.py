import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class Dimensions(unittest.TestCase):
    def test_orientation(self):
        self.assertFalse(same_fields("Export 1920x1080", "1080x1920 экспортлох"))

    def test_depth(self):
        self.assertFalse(same_fields("Grid 16 × 32 × 64", "16 × 64 × 32 тор"))

    def test_pairing(self):
        self.assertFalse(same_fields("640x480 or 800x600", "640x600 эсвэл 800x480"))

    def test_reorder(self):
        self.assertTrue(same_fields("640x480 or 800x600", "800 × 600 эсвэл 640 × 480"))
