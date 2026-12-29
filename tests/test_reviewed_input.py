import ast
import json
import unittest
import unicodedata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


class ReviewedInput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        examples = Path(__file__).resolve().parents[1] / "examples"
        path, = (p for p in examples.glob("*.ipynb")
                 if "def load_reviewed_dataset(" in p.read_text(encoding="utf-8"))
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        source, = ("".join(c["source"]) for c in cells
                   if "def load_reviewed_dataset(" in "".join(c["source"]))
        functions = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]
        scope = {"text_col": "transcription", "unicodedata": unicodedata}
        exec(compile(ast.Module(functions, type_ignores=[]), str(path), "exec"), scope)
        cls.load = staticmethod(scope["load_reviewed_dataset"])
        cls.clean = staticmethod(scope["add_clean_text"])

    def test_transcript_mapping_from_clean_namespace(self):
        for raw, expected in [("  е\u0308ж\t  Ө\u00a0Ү\n", "ёж Ө Ү"),
                              (None, ""), (" \n\t ", ""), ("А-Б, 123!", "А-Б, 123!")]:
            with self.subTest(raw=raw):
                self.assertEqual(self.clean({"transcription": raw}), {"text": expected})

    def setUp(self):
        self.spec = dict(repo="example", config="demo", revision="a"*40,
                         license="cc-by-4.0", text_col="text")
        self.info = SimpleNamespace(sha=self.spec["revision"], private=False,
                                    gated=False, card_data={"license": "cc-by-4.0"})
        self.inspect = Mock(return_value=self.info)
        class Split(list):
            column_names = ["audio", "text"]
        self.read = Mock(return_value={"train": Split([1]), "test": Split([2])})

    def test_revision_bound(self):
        for license_id in ("cc-by-4.0", ["cc-by-4.0"]):
            self.info.card_data = {"license": license_id}
            self.assertIs(self.load(self.spec, self.inspect, self.read), self.read.return_value)
            self.inspect.assert_called_with("example", revision=self.info.sha)
            self.read.assert_called_with("example", name="demo", revision=self.info.sha)

    def test_unknown_or_changed_terms(self):
        for terms in (None, {}, {"license": "other"}, {"license": ["cc-by-4.0", "other"]}):
            self.info.card_data = terms
            with self.assertRaises(RuntimeError):
                self.load(self.spec, self.inspect, self.read)
        self.read.assert_not_called()

    def test_visibility_or_revision_changed(self):
        for key, value in (("sha", "b"*40), ("private", True), ("gated", "auto")):
            info = SimpleNamespace(**{**vars(self.info), key: value})
            with self.assertRaises(RuntimeError):
                self.load(self.spec, Mock(return_value=info), self.read)
        self.read.assert_not_called()

    def test_no_substitute_on_failure(self):
        self.read.side_effect = OSError()
        with self.assertRaises(OSError):
            self.load(self.spec, self.inspect, self.read)
        self.read.assert_called_once()

    def test_requires_original_split_and_columns(self):
        self.read.return_value["test"].column_names = ["audio"]
        with self.assertRaises(ValueError):
            self.load(self.spec, self.inspect, self.read)
        del self.read.return_value["test"]
        with self.assertRaises(ValueError):
            self.load(self.spec, self.inspect, self.read)
