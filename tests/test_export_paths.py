import ast
import json
import tempfile
import unittest
from pathlib import Path


class ExportPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        examples = Path(__file__).resolve().parents[1] / "examples"
        path, = (p for p in examples.glob("*.ipynb")
                 if "def find_quantized(" in p.read_text(encoding="utf-8"))
        source = "".join(json.loads(path.read_text(encoding="utf-8"))["cells"][-1]["source"])
        fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
                  and n.name == "find_quantized")
        scope = {}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope)
        cls.find = staticmethod(scope["find_quantized"])

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name) / "export"
        self.other = self.root.with_name("export_gguf")
        self.root.mkdir()
        self.other.mkdir()
        self.name = "sample.Q4_K_M.gguf"
        self.data = b"GGUF" + bytes(40)

    def test_sibling(self):
        (self.other / "sample.F16.gguf").write_bytes(self.data)
        (self.root.parent / self.name).write_bytes(self.data)
        expected = self.other / self.name
        expected.write_bytes(self.data)
        self.assertEqual(self.find(self.root), expected)

    def test_original(self):
        expected = self.root / self.name.lower()
        expected.write_bytes(self.data)
        self.assertEqual(self.find(self.root), expected)

    def test_incomplete(self):
        for content in (b"", b"GGUF", b"BAD!" + bytes(40)):
            (self.other / self.name).write_bytes(content)
            with self.assertRaises(ValueError):
                self.find(self.root)

    def test_missing_or_ambiguous(self):
        with self.assertRaises(ValueError):
            self.find(self.root)
        for directory in (self.root, self.other):
            (directory / self.name).write_bytes(self.data)
        with self.assertRaises(ValueError):
            self.find(self.root)
