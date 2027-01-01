import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class QtFields(unittest.TestCase):
    def test_number_not_literal(self):
        self.assertFalse(same_fields("Page %1", "Хуудас 1"))

    def test_localized(self):
        self.assertFalse(same_fields("%L2 files", "%2 файл"))

    def test_plural(self):
        self.assertFalse(same_fields("%n files", "Файлууд"))

    def test_reorder(self):
        self.assertTrue(same_fields("%1 of %2", "%2-оос %1"))
