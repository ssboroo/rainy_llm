import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class FileFields(unittest.TestCase):
    def test_file_corruption(self):
        for source, target in [
            ("Save .docx", ".doc файл"), ("*.zip", "*.rar"),
            ("{src}.csv {dst}.xlsx", "{src}.xlsx {dst}.csv"),
            ("{name}.tar.gz", "{name}.tar"),
            ("%1$s.png", "%1$d.png"), ("%(path)s", "%(file)s"),
            ("{name}.pdf", "{name} .pdf"), ("Open .srt", ".srt .srt"),
        ]:
            with self.subTest(source=source):
                self.assertFalse(same_fields(source, target))

    def test_preserved_fields(self):
        self.assertTrue(same_fields("Export {src}.csv as {dst}.xlsx",
                                    "{dst}.xlsx болгон {src}.csv файлыг экспортлох"))
        self.assertTrue(same_fields("Size: 1.5 MB.", "Хэмжээ 1.5 МБ."))
