import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class CalendarDirectives(unittest.TestCase):
    def test_year(self):
        self.assertFalse(same_fields("%Y-%m-%d", "%y-%m-%d"))

    def test_minutes(self):
        self.assertFalse(same_fields("%H:%M:%S", "%H:%m:%S"))

    def test_timezone(self):
        self.assertFalse(same_fields("%H:%M %z", "%H:%M"))

    def test_reorder(self):
        self.assertTrue(same_fields("%d/%m/%Y", "%Y-%m-%d"))
