import json
import unittest
from unittest.mock import Mock

from scripts.execute_rainydive_plan import ActionHandler, PlanResult, execute_plan


class NativeText(unittest.TestCase):
    def test_invalid_late_text_blocks_entire_plan(self):
        for text in ("report\x00.txt", "name\ud800"):
            with self.subTest(text=text):
                callback = Mock(return_value=True)
                handler = ActionHandler(callback, callback)
                plan = {"steps": [
                    {"action": "mute", "params": {}},
                    {"action": "type_text", "params": {"text": text}},
                ]}
                result = execute_plan(json.dumps(plan), {"mute": handler, "type_text": handler}, callback)
                self.assertEqual(result, PlanResult(0, "invalid_plan"))
                callback.assert_not_called()
