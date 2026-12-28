import io
import unittest

from scripts.translation_lines import checked_translation, serve_lines


class TranslationLines(unittest.TestCase):
    def test_keep_format(self):
        for source, answer in [
            ("Copy (Ctrl+C)", "Хуулах (Ctrl+C)"),
            ("17% done", "17% дууссан"),
            ("Export {n} items", "{n} зүйл гаргах"),
            ("Retry %s in 15 seconds", "%s-г 15 секундийн дараа дахин оролдох"),
            ("Open {1}.txt", "{1}.txt-г нээх"),
        ]:
            self.assertEqual(checked_translation(source, answer), answer)

    def test_reject_changed_format(self):
        for source, answer in [
            ("Copy (Ctrl+C)", "Хуулах"),
            ("Copy (Ctrl+C)", "Хуулах (Ctrl+Cmd+C)"),
            ("{n} + {n}", "{n} нийлбэр"),
            ("Run %s %d", "Ажиллуулах %d %s"),
            ("Open {1}.txt", "{1}.csv-г нээх"),
            ("30 minutes", "300 минут"),
            ("-5 degrees", "5 хэм"),
            ("Open .zip", ".txt нээх"),
            ("From 3 to 5", "5-аас 3 хүртэл"),
            ("Copy", "Хуулах\nНээх"),
            ("Copy", "Хуулах\u2028Нээх"),
            ("Copy", "Хуулах\u202e"),
        ]:
            self.assertEqual(checked_translation(source, answer), "")

    def test_lines_and_utf8_limits(self):
        sent = []
        def model(text):
            sent.append(text)
            if text == "fail":
                raise ValueError()
            return "хуулбар" if text == "long" else "за"

        inp = io.StringIO("ok\r\nfail\nlong\n\nнэг\nx\ty\nend\n")
        out = io.StringIO()
        serve_lines(inp, out, model, input_bytes=4, output_bytes=4)
        self.assertEqual(sent, ["ok", "fail", "long", "end"])
        self.assertEqual(out.getvalue(), "за\n\n\n\n\n\nза\n")
