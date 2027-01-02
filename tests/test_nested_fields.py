import unittest
import sys
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class NestedFields(unittest.TestCase):
    def test_changed_object(self):
        self.assertFalse(same_fields("Open {file.name}", "{folder.name} нээх"))

    def test_changed_key(self):
        self.assertFalse(same_fields("Read {row[unit]}", "{row[cost]} унших"))

    def test_dropped_mustache(self):
        self.assertFalse(same_fields("Hello {{ user.name }}", "Сайн уу {user.name}"))

    def test_reorder(self):
        self.assertTrue(same_fields("{row[id]}: ${file.name}", "${file.name} — {row[id]}"))
