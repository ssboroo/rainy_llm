import json
import unittest
from unittest.mock import Mock

from scripts.dive_preview import preview, preview_audio


def command(app):
    return {"action": "open_app", "params": {"app": app}}


class DivePreview(unittest.TestCase):
    def test_app_intent_shape_and_agreement(self):
        for phrase, name in [("Тооны  машин нээ.", "Calculator"),
                             ("Тэмдэглэлийн дэвтрийг нээгээрэй", "Notepad")]:
            with self.subTest(name=name):
                result = preview(phrase, json.dumps(command(name)))
                self.assertIs(result["dry_run"], True)
                self.assertEqual(result["intent"], {"kind": "open_app", "app": name.lower()})
                self.assertNotIn(name, result["reply_mn"])
                other = "Calculator" if name == "Notepad" else "Notepad"
                self.assertIsNone(preview(phrase, json.dumps(command(other))))

    def test_no_partial_plan_or_duplicate_keys(self):
        app = command("Notepad")
        raw = json.dumps(app)
        for bad in [
            json.dumps({"steps": [app, command("Calculator")]}),
            json.dumps({"steps": [app, app]}),
            json.dumps({"steps": [app, {"action": "unknown", "params": {}}]}),
            json.dumps({**app, "steps": [app]}),
            json.dumps({"action": "open_app", "params": {"app": "Notepad", "args": "x"}}),
            '{"action":"copy","action":"open_app","params":{"app":"Notepad"}}',
            raw + raw, raw + " extra", "x\n" + raw, raw + " " * 513, None, app,
        ]:
            with self.subTest(bad=bad):
                self.assertIsNone(preview("Нотпад нээ", bad))

    def test_closed_phrases(self):
        for text in ("Тооны машин бүү нээ", "Тооны машин нээ гэж битгий хэл",
                     "Тооны машин нээ тэгээд хуул", "Тооны машин нээ?",
                     "Тооны машин\nнээ", "Тооны\u200b машин нээ", None, ""):
            self.assertIsNone(preview(text, json.dumps(command("Calculator"))))

    def test_preview_only_reads_fixed_reply_after_agreement(self):
        decoder = Mock(return_value="Тооны машин нээ")
        model = Mock(return_value=json.dumps(command("Calculator")))
        render = Mock()
        def run(samples):
            return preview_audio(samples, transcribe=decoder, predict=model, render=render)

        for samples in ([], [0.] * 8, [float("nan")], [1.1], [.1, -.1] * 80001,
                        [.125] * 16000, [-.25] * 16000, [1.] * 16000, [-1.] * 16000):
            self.assertIsNone(run(samples))
        decoder.assert_not_called()
        model.assert_not_called()
        render.assert_not_called()
        result = run([.1, -.1])
        self.assertEqual(model.call_args.args[0][-1], {"role": "user", "content": decoder.return_value})
        render.assert_called_once_with(result["reply_mn"])
        model.return_value = json.dumps(command("Notepad"))
        self.assertIsNone(run([.1, -.1]))
        decoder.return_value = "Нотпад бүү нээ"
        self.assertIsNone(run([.1, -.1]))
        self.assertEqual(model.call_count, 2)
        self.assertEqual(render.call_count, 1)
