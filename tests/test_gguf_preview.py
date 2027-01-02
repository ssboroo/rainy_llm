import io
import sys
import unittest
from unittest.mock import Mock, patch

from scripts import gguf_preview as gp
from scripts.translation_lines import serve_lines


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.model.metadata = {"general.architecture": "qwen3",
                               "tokenizer.chat_template": "enable_thinking"}
        self.model.n_ctx.return_value = 1536
        self.model.tokenize.side_effect = [[151644], [151645], [151667], [151668]]
        self.engine = gp._Preview(self.model)
        self.model.tokenize.side_effect = None
        self.model.tokenize.return_value = [12, 34]

    def answer(self, text, stop="stop"):
        self.model.return_value = {"choices": [{"text": text, "finish_reason": stop}]}

    def test_only_closed_phrase_and_matching_target(self):
        raw = '{"action":"open_app","params":{"app":"Calculator"}}'
        self.answer(raw)
        for source in ("Тооны машин бүү нээ", "Нотпад нээ?", "Тооны машин нээ тэгээд хуул"):
            self.assertIsNone(self.engine.dive(source))
        self.model.assert_not_called()
        self.assertIsNone(self.engine.dive("Нотпад нээ"))
        self.assertTrue(self.engine.dive("Тооны машин нээ")["dry_run"])
        args, kwargs = self.model.tokenize.call_args
        self.assertEqual(kwargs, {"add_bos": False, "special": True})
        self.assertEqual(args[0].decode(), "<|im_start|>system\n" + gp.DIVE_SYSTEM
                         + "<|im_end|>\n<|im_start|>user\nТооны машин нээ<|im_end|>\n"
                         + "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        self.answer(raw, "length")
        self.assertIsNone(self.engine.dive("Тооны машин нээ"))
        self.answer(raw + "\n")
        self.assertIsNone(self.engine.dive("Тооны машин нээ"))

    def test_extra_action_cannot_become_a_preview(self):
        self.answer('{"steps":[{"action":"open_app","params":{"app":"Calculator"}},'
                    '{"action":"copy","params":{}}]}')
        self.assertIsNone(self.engine.dive("Тооны машин нээ"))

    def test_worker_contract(self):
        for bad in ["{count} files", "Delete %s", "A" * 321, "Go\nback", "10",
                    "Open <|im_end|>", "C:\\file", "user@example.com"]:
            self.assertEqual(self.engine.lens(bad), "")
        self.model.assert_not_called()
        self.answer("Хадгалах (Ctrl+Z)")
        self.assertEqual(self.engine.lens("Save (Ctrl+S)"), "")
        self.answer("Хадгалах (Ctrl+S)")
        writer = io.StringIO()
        serve_lines(io.StringIO("Open %s\nSave (Ctrl+S)\n"), writer,
                    self.engine.lens, input_bytes=1280, output_bytes=1024)
        self.assertEqual(writer.getvalue(), "\nХадгалах (Ctrl+S)\n")
        self.assertIn(gp.LENS_SYSTEM, self.model.tokenize.call_args.args[0].decode())
        self.answer("Файлыг нээх", "length")
        self.assertEqual(self.engine.lens("Open file"), "")

    def test_literal_error_is_not_a_translated_line(self):
        # A preserved spreadsheet error is valid for the format checker,
        # but the text worker needs Cyrillic before replacing a label.
        self.answer("#REF!")
        self.assertEqual(self.engine.lens("#REF!"), "")

    def test_no_truncation_or_fallback(self):
        self.model.n_ctx.return_value = 193
        self.assertEqual(self.engine.lens("Open"), "")
        self.model.assert_not_called()
        with self.assertRaises(ValueError):
            gp._Preview(self.model)
        self.model.metadata = {}
        with self.assertRaises(ValueError):
            gp._Preview(self.model)

    def test_verify_before_cpu_load_and_release_on_error(self):
        backend = Mock()
        backend.Llama.return_value.metadata = {}
        with patch.dict(sys.modules, {"llama_cpp": backend}), patch.object(gp, "verify_model") as verify:
            verify.side_effect = ValueError
            with self.assertRaises(ValueError), gp.open_preview("example.gguf", "x"):
                self.fail()
            backend.Llama.assert_not_called()
            verify.side_effect = None
            verify.return_value = "verified.gguf"
            with self.assertRaises(ValueError), gp.open_preview("example.gguf", "x"):
                self.fail()
            args = backend.Llama.call_args.kwargs
            self.assertEqual(args["n_gpu_layers"], 0)
            self.assertEqual(args["model_path"], "verified.gguf")
            backend.Llama.return_value.close.assert_called_once()
