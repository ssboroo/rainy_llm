import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class NumberedAcronyms(unittest.TestCase):
    def test_format_substitution(self):
        self.assertFalse(same_fields("Export MP4", "AV4 экспортлох"))

    def test_suffix_swap(self):
        self.assertFalse(same_fields("Convert MP3 to MP4", "MP3-ыг MP3 болгох"))
        self.assertFalse(same_fields("USB3 and MP4", "USB4 ба MP3"))

    def test_reorder(self):
        self.assertTrue(same_fields("MP4 over USB3", "USB3-аар MP4 дамжуулах"))
