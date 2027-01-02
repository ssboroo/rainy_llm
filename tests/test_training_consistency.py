import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields, training_plan


class TrainingConsistency(unittest.TestCase):
    def test_units_follow_values(self):
        self.assertFalse(same_fields("48 kHz, 10 ms", "10 kHz, 48 ms"))
        self.assertFalse(same_fields("{a} MB, {b} GB", "{b} MB, {a} GB"))
        self.assertTrue(same_fields("48 kHz, 10 ms", "10 ms, 48 kHz"))

    def test_duplicate_keys(self):
        for text in ['{"action":"save","action":"mute","params":{}}',
                     '{"action":"set_volume","params":{"level":90,"level":10}}']:
            with self.assertRaises(ValueError):
                training_plan(text)

    def test_executor_limit(self):
        step = {"action": "mute", "params": {}}
        training_plan(json.dumps({"steps": [step] * 20}))
        with self.assertRaises(ValueError):
            training_plan(json.dumps({"steps": [step] * 21}))
