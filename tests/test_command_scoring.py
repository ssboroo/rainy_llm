import json
import tempfile
import unittest
from pathlib import Path

from scripts.eval_rainydive_lens import load_predictions, score


class CommandScoring(unittest.TestCase):
    def test_ambiguous_predictions_cannot_overwrite_an_error(self):
        rows = [
            '{"id":"a","prediction":{"action":"undo","action":"copy","params":{}}}',
            '{"id":"a","prediction":{"steps":[{"params":{"level":5,"level":7}}]}}',
            '{"id":"a","id":"b","prediction":"text"}',
            '{"id":"a","prediction":"first","prediction":"second"}',
            '{"id":"a","prediction":"first","output":"second"}',
            '{"id":"a","output":"first"}\n\n{"id":"a","response":"second"}',
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.jsonl"
            for data in rows:
                path.write_text(data, encoding="utf-8")
                with self.subTest(data=data), self.assertRaisesRegex(
                        ValueError, r"^Invalid or ambiguous prediction on line [13]$"):
                    load_predictions(path)
            path.write_text('\n{"id":"a","output":"хариу"}\n{"id":"b","response":"үгүй"}',
                            encoding="utf-8")
            self.assertEqual(load_predictions(path), {"a": "хариу", "b": "үгүй"})

    def test_structured_commands_but_only_text_translations(self):
        command = {"action": "undo", "params": {}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.jsonl"
            path.write_text("\n".join(json.dumps({"id": key, "prediction": value})
                                      for key, value in [("a", command), ("b", {"text": "Хадгалах"})]),
                            encoding="utf-8")
            preds = load_predictions(path, translation_ids={"b"})
        self.assertEqual(json.loads(preds["a"]), command)
        self.assertEqual(preds["b"], "")

    def test_same_action_with_wrong_parameters(self):
        for action, key, expected, actual in [
            ("scroll", "direction", "down", "up"),
            ("type_text", "text", "AbC ", "abc"),
            ("open_url", "url", "https://example.org/A", "https://example.org/a"),
        ]:
            with self.subTest(action=action):
                row = {"id": "a", "product": "rainydive", "messages": [{}, {"content": "test"}],
                       "expected": {"action": action, "params": {key: expected}}}
                prediction = json.dumps({"params": {key: actual}, "action": action})
                report = score([row], {"a": prediction})
                self.assertEqual(report["metrics"]["RAINY_DIVE_ACTION_ACC"], 1)
                self.assertEqual(report["diagnostics"]["parameter_mismatches"], 1)
                self.assertFalse(report["details"][0]["strict_command_ok"])

    def test_plan_mismatch_categories(self):
        first = {"action": "copy", "params": {}}
        last = {"action": "scroll", "params": {"direction": "down"}}
        row = {"id": "a", "product": "rainydive", "messages": [{}, {"content": "test"}],
               "expected": {"steps": [first, last]}}
        for steps, strict, params in [
            ([first, last], True, False),
            ([first, {"action": "scroll", "params": {"direction": "up"}}], False, True),
            ([last, first], False, False),
            ([first, {}], False, False),
        ]:
            with self.subTest(steps=steps):
                report = score([row], {"a": json.dumps({"steps": steps})})
                self.assertEqual(report["details"][0]["strict_command_ok"], strict)
                self.assertEqual(report["details"][0]["parameter_mismatch"], params)

    def test_line_format_is_separate_from_legacy_substring_score(self):
        row = {"id": "b", "product": "rainylens", "messages": [{}, {"content": "Save (Ctrl+S)"}],
               "required_tokens": ["Ctrl+S"], "reference": "Хадгалах (Ctrl+S)"}
        for text in ["Хадгалах (Ctrl+S2)", "Хадгалах (Ctrl+S+X)", "Ctrl+S Ctrl+S хадгалах",
                     "Хадгалах\n(Ctrl+S)"]:
            with self.subTest(text=text):
                report = score([row], {"b": text})
                self.assertTrue(report["details"][0]["tokens_ok"])
                self.assertFalse(report["details"][0]["format_ok"])
                self.assertEqual(report["diagnostics"]["format_failures"], 1)
        self.assertTrue(score([row], {"b": row["reference"]})["details"][0]["format_ok"])
        row.update(messages=[{}, {"content": "Save"}], required_tokens=[], reference="Хадгалах")
        for pred in [{}, {"b": None}, {"b": "  "}, {"b": {"text": "Хадгалах"}}]:
            self.assertFalse(score([row], pred)["details"][0]["format_ok"])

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
