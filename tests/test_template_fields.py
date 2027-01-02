import unittest
import sys
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class TemplateFields(unittest.TestCase):
    def test_dollar(self):
        self.assertFalse(same_fields("Open ${file}", "{file} нээх"))

    def test_double(self):
        self.assertFalse(same_fields("Owner {{name}}", "Эзэмшигч {name}"))

    def test_reorder(self):
        self.assertTrue(same_fields("{{name}} in ${file}", "${file} доторх {{name}}"))
