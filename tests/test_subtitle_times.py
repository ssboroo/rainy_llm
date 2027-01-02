import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class SubtitleTimes(unittest.TestCase):
    def test_milliseconds_must_stay_with_seconds(self):
        self.assertFalse(same_fields("00:01:02,100 to 00:01:04,200",
                                     "00:01:02,200 – 00:01:04,100"))

    def test_separator(self):
        self.assertFalse(same_fields("00:01:02,100", "00:01:02.100"))

    def test_reversed_range(self):
        self.assertFalse(same_fields("00:01:02.100 --> 00:01:04.200",
                                     "00:01:04.200 --> 00:01:02.100"))

    def test_preserve_range(self):
        self.assertTrue(same_fields("Cue 00:01:02,100 --> 00:01:04,200",
                                    "00:01:02,100 --> 00:01:04,200 хэсэг"))
