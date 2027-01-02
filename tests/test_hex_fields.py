import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class HexFields(unittest.TestCase):
    def test_changed_channel(self):
        self.assertFalse(same_fields("Fill #ff8800", "#aa8800 өнгөөр дүүргэх"))

    def test_alpha(self):
        self.assertFalse(same_fields("Use #aabbccff", "#aabbcc ашиглах"))

    def test_short(self):
        self.assertFalse(same_fields("Use #abc", "#cab ашиглах"))

    def test_reorder(self):
        self.assertTrue(same_fields("#abcf or #00ffaa", "#00ffaa эсвэл #abcf"))
