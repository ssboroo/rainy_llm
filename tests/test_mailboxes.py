import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class Mailboxes(unittest.TestCase):
    def test_recipient(self):
        self.assertFalse(same_fields("help@example.org", "sales@example.org"))

    def test_tag(self):
        self.assertFalse(same_fields("team+mn@example.org", "team@example.org"))

    def test_host(self):
        self.assertFalse(same_fields("a@one.example", "a@two.example"))

    def test_move(self):
        self.assertTrue(same_fields("Contact help@example.org.", "help@example.org хаягаар холбогдоно уу."))
