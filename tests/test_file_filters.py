import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class FileFilters(unittest.TestCase):
    def test_missing_wildcard(self):
        self.assertFalse(same_fields("Images (*.png)", "Зураг (.png)"))

    def test_all_files(self):
        self.assertFalse(same_fields("All files (*.*)", "Бүх файл"))

    def test_reversed_archive_suffix(self):
        self.assertFalse(same_fields("Open .tar.gz", ".gz.tar нээх"))

    def test_reordered_filters(self):
        self.assertTrue(same_fields("*.zip or *.tar.gz", "*.tar.gz эсвэл *.zip"))
