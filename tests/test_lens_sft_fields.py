import sys
from pathlib import Path
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class LensFields(unittest.TestCase):
    def test_reordered_fields_and_units(self):
        self.assertTrue(same_fields("{0} of {1}", "Нийт {1} хуудасны {0}"))
        self.assertTrue(same_fields("{0} MB", "{0} МБ-аас том"))

    def test_corruption(self):
        for source, target in [
            ("{0} {0}", "{0}"), ("PDF", "PNG"), ("Ctrl+Shift+S", "Ctrl+S"),
            ("12.5 mm", "125 mm"), ("80%", "80"), ("300 DPI", "300"),
            ("%s %s", "%s"), ("%.1f%%", "%.2f%%"), ("10 MB", "10 ГБ"),
            ("12.5 mm", "12.5"), ("{user}", "{name}"), ("OCR", "OCR OCR"),
        ]:
            with self.subTest(source=source, target=target):
                self.assertFalse(same_fields(source, target))

    def test_shortcuts_and_sheet_errors(self):
        for source, target in [
            ("Ctrl + P", "Ctrl + S"), ("Ctrl++", "Ctrl+-"),
            ("Option+Left", "Option+Right"), ("Ctrl+,", "Ctrl+."),
            ("F2", "2"), ("Esc", ""), ("#REF!", "REF"),
            ("#DIV/0!", "DIV 0"), ("#N/A", "#N/A #N/A"),
        ]:
            with self.subTest(source=source):
                self.assertFalse(same_fields(source, target))
        self.assertTrue(same_fields("Ctrl + P", "Ctrl + P дарна уу"))
        self.assertTrue(same_fields("F2", "F2-ыг дарна уу"))
