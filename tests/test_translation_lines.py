import io
import unittest

from scripts.translation_lines import checked_translation, serve_lines


class TranslationLines(unittest.TestCase):
    def test_literal_spreadsheet_errors(self):
        for code in ("#NULL!", "#REF!", "#DIV/0!", "#N/A", "#VALUE!", "#NAME?",
                     "#NUM!", "#CALC!", "#SPILL!"):
            with self.subTest(code=code):
                self.assertEqual(checked_translation(code, code), code)
                self.assertEqual(checked_translation("Error " + code, "Алдаа " + code),
                                 "Алдаа " + code)
                for bad in ("Алдаа", "Алдаа " + code * 2, "Алдаа " + code.lower()):
                    self.assertEqual(checked_translation("Error " + code, bad), "")
        for source, answer in [
            ("Error #REF!", "Алдаа #VALUE!"),
            ("#NULL!", "#NULL! алдаа"),
            ("#NULL!", "#NULL!\n"),
            ("#UNKNOWN!", "#UNKNOWN!"),
            ("Hello", "Hello"),
            ("#REF! then #NULL!", "#NULL! дараа #REF!"),
        ]:
            self.assertEqual(checked_translation(source, answer), "")

    def test_standalone_keys(self):
        for key in ("F1", "F12", "F24", "Esc"):
            target = key + " дарна уу"
            self.assertEqual(checked_translation("Press " + key, target), target)
            self.assertEqual(checked_translation("Press " + key, target[1:]), "")
        self.assertEqual(checked_translation("Escape route", "Гарах зам"), "Гарах зам")
        self.assertEqual(checked_translation("Escalate", "Шилжүүлэх"), "Шилжүүлэх")

    def test_shortcut_preservation(self):
        for chord in ("Ctrl + Shift + P", "Alt\u00a0+Tab", "Control + F5",
                      "Win+Shift + S", "Ctrl++", "Cmd+-", "Ctrl+Alt+Pause"):
            with self.subTest(chord=chord):
                source = f"Show ({chord})"
                target = f"Харуулах ({chord})"
                self.assertEqual(checked_translation(source, target), target)
                for altered in ("Харуулах", target + " " + chord,
                                target.replace("+", "+A+", 1)):
                    self.assertEqual(checked_translation(source, altered), "")

        for source, altered in [
            ("Start Alt + A", "Эхлэх Ctrl + A"),
            ("Paste Ctrl+V", "Буулгах Ctrl+V+X"),
            ("Paste Ctrl+V", "Буулгах Ctrl+V+"),
            ("Paste Ctrl+V", "Буулгах Ctrl+V + X"),
            ("Left Ctrl+L, right Ctrl+R", "Зүүн Ctrl+R, баруун Ctrl+L"),
            ("Show Ctrl + P", "Харуулах Ctrl+P"),
            ("Show Ctrl+K", "Харуулах Ctrl+K"),
        ]:
            self.assertEqual(checked_translation(source, altered), "")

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
