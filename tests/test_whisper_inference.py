"""Exercise the notebook inference helpers without downloading or training."""
import ast
import json
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


class InferencePrecision(unittest.TestCase):
    def check_device(self, device, expected):
        path = Path(__file__).resolve().parents[1] / "examples" / "kaggle_whisper_mn_stt.ipynb"
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        source, = ("".join(c["source"]) for c in cells
                   if "def load_whisper_for_inference(" in "".join(c["source"]))
        helpers = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]
        torch = SimpleNamespace(float16="half", float32="float",
                                cuda=SimpleNamespace(is_available=lambda: device == "cuda"),
                                device=lambda name: SimpleNamespace(type=name),
                                no_grad=nullcontext)
        base, adapter, processor, features = Mock(), Mock(), Mock(), Mock()
        model = Mock()
        model.to.return_value = model.eval.return_value = model
        adapter.from_pretrained.return_value.merge_and_unload.return_value = model
        processor.feature_extractor.return_value.input_features = features
        processor.batch_decode.return_value = ["өглөөний мэнд"]
        scope = dict(torch=torch, processor=processor, SAVE_DIR="local", BASE_MODEL="base",
                     WhisperForConditionalGeneration=base, TARGET_SR=16000,
                     LANGUAGE="mongolian", TASK="transcribe", normalize_mn=str.strip,
                     librosa=SimpleNamespace(load=lambda *a, **kw: ([0.0], 16000)))
        exec(compile(ast.Module(helpers, type_ignores=[]), str(path), "exec"), scope)
        with patch.dict(sys.modules, {"peft": SimpleNamespace(PeftModel=adapter)}):
            tuned, dev = scope["load_whisper_for_inference"]()
        self.assertEqual(dev.type, device)
        loaded = base.from_pretrained.call_args.kwargs["torch_dtype"]
        self.assertEqual(loaded, expected)
        model.dtype = loaded
        self.assertEqual(scope["transcribe_wav"]("sample.wav", tuned, dev), "өглөөний мэнд")
        features.to.assert_called_once_with(dev, dtype=loaded)
        model.generate.assert_called_once_with(input_features=features.to.return_value,
                                               language="mongolian", task="transcribe",
                                               max_new_tokens=225)

    def test_cpu(self):
        self.check_device("cpu", "float")

    def test_cuda(self):
        self.check_device("cuda", "half")
