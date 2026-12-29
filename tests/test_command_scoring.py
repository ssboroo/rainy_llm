import json
import unittest
from pathlib import Path

from scripts.eval_rainydive_lens import score


class CommandScoring(unittest.TestCase):
    def result(self, prediction):
        row = {"id": "case", "product": "rainydive",
               "messages": [{}, {"content": "Буцаах"}],
               "expected": {"action": "undo", "params": {}}}
        return score([row], {"case": prediction})["details"][0]

    def test_reject_ambiguous_or_invalid_commands(self):
        single = '{"action":"undo","params":{}}'
        for prediction in [
            single + '{"action":"copy","params":{}}',
            single + " extra",
            '{"action":"copy","action":"undo","params":{}}',
            '{"action":"find","params":{"query":"x","query":"y"}}',
            '{"action":[],"params":{}}',
            '{"action":"scroll","params":{"direction":[]}}',
            '{"steps":[' + single + ',{"action":"invalid","params":{}}]}',
            None,
        ]:
            with self.subTest(prediction=prediction):
                result = self.result(prediction)
                for field in ("json_valid", "action_ok", "exact"):
                    self.assertFalse(result[field])

    def test_ordered_steps_are_not_one_action(self):
        result = self.result('{"steps":[{"action":"undo","params":{}},'
                             '{"action":"copy","params":{}}]}')
        self.assertTrue(result["json_valid"])
        self.assertFalse(result["action_ok"])
        self.assertFalse(result["exact"])
        self.assertTrue(self.result(' {"params":{},"action":"undo"} ')["exact"])

    def test_unknown_step_invalidates_whole_plan(self):
        result = self.result('{"steps":[{"action":"undo","params":{}},'
                             '{"action":"not_supported","params":{}}]}')
        for field in ("json_valid", "action_ok", "exact"):
            self.assertFalse(result[field])

    def test_standalone_scorer_tracks_offline_schema(self):
        root = Path(__file__).resolve().parents[1]
        notebook = root / "examples/kaggle_unsloth_qwen3_4b_rainydive_lens.ipynb"
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        source = "".join(next(c for c in cells if c.get("id") == "rdl-eval")["source"])
        compile(source, notebook.name, "exec")
        # Compare source without executing notebook code or loading any weights.
        for filename, start, end in [
            ("build_rainydive_lens_dataset.py", "NO_PARAM_ACTIONS =", "TOKEN_RE ="),
            ("eval_rainydive_lens.py", "def _unique_keys(", "def chr_f("),
        ]:
            script = (root / "scripts" / filename).read_text(encoding="utf-8")
            self.assertIn(script[script.index(start):script.index(end)].strip(), source)
        self.assertIn("obj = extract_json(pred)\n        valid = obj is not None", source)
        self.assertIn("valid and action_list(obj) == action_list(exp)", source)
