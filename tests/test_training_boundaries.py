import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields, training_plan


class TrainingBoundaries(unittest.TestCase):
    def test_hidden_controls_in_nested_or_single_action(self):
        for control in ("\x00", "\u202e", "\u2066", "\ud800"):
            step = {"action": "save_as", "params": {"filename": "file" + control + "txt"}}
            for plan in (step, {"steps": [{"action": "mute", "params": {}}, step]}):
                with self.subTest(control=repr(control)), self.assertRaises(ValueError):
                    training_plan(json.dumps(plan))

    def test_valid_unicode(self):
        step = {"action": "type_text", "params": {"text": "Монгол العربية"}}
        self.assertEqual(json.loads(training_plan(json.dumps(step))), step)

    def test_reserved_labels_match_runtime(self):
        for label in ("Git", "Gitea", "'Home'", "'_Sidebar'", "'_Footer'"):
            with self.subTest(label=label):
                self.assertFalse(same_fields("Open " + label, "Нээх"))
                self.assertTrue(same_fields("Open " + label, label + "-ийг нээх"))
