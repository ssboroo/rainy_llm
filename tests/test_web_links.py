import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class WebLinks(unittest.TestCase):
    def test_domain(self):
        self.assertFalse(same_fields("https://one.example", "https://two.example"))

    def test_path(self):
        self.assertFalse(same_fields("https://a.example/help", "https://a.example/home"))

    def test_query(self):
        self.assertFalse(same_fields("https://a.example/?lang=en", "https://a.example/?lang=mn"))

    def test_moved_link(self):
        self.assertTrue(same_fields("Visit https://a.example/help.", "https://a.example/help руу орно уу."))
