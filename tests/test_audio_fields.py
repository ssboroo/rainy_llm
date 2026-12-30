import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class AudioFields(unittest.TestCase):
    def test_signed_values(self):
        for source, target in [
            ("-12 dB", "12 dB"), ("+3.5 dB", "-3.5 dB"),
            ("−1 dBFS", "1 dBFS"), ("-20%", "20%"),
            ("-3 dB, +3 ms", "+3 dB, -3 ms"),
            ("-14 LUFS", "-14 dB"), ("{gain} dB", "{gain}"),
        ]:
            with self.subTest(source=source):
                self.assertFalse(same_fields(source, target))

    def test_reordering(self):
        self.assertTrue(same_fields("-3 dB, +3 ms", "+3 ms, -3 dB"))
        self.assertTrue(same_fields("UTF-8 at -1 dBFS", "-1 dBFS, UTF-8"))
