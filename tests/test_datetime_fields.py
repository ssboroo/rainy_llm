import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class CalendarFields(unittest.TestCase):
    def test_date(self):
        self.assertFalse(same_fields("On 2026-03-08", "2026-08-03-нд"))

    def test_clock(self):
        self.assertFalse(same_fields("At 09:15", "15:09-д"))

    def test_seconds(self):
        self.assertFalse(same_fields("At 09:15:30", "09:30:15-д"))

    def test_reorder(self):
        self.assertTrue(same_fields("At 09:15 on 2026-03-08", "2026-03-08-ны 09:15-д"))
