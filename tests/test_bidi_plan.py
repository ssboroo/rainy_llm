import json
import unittest
from unittest.mock import Mock
from scripts.execute_rainydive_plan import ActionHandler, PlanResult, execute_plan


class DisplayOrder(unittest.TestCase):
    def test_no_side_effect_before_disguised_filename(self):
        run = Mock(return_value="applied")
        confirm = Mock(return_value=True)
        handler = ActionHandler(run, lambda _: True)
        for code in [0x61c, 0x200e, 0x200f, *range(0x202a, 0x202f), *range(0x2066, 0x206a)]:
            plan = json.dumps({"steps": [
                {"action": "mute", "params": {}},
                {"action": "save_as", "params": {"filename": "тайлан" + chr(code) + "fdp.exe"}},
            ]})
            self.assertEqual(execute_plan(plan, {"mute": handler, "save_as": handler}, confirm),
                             PlanResult(0, "invalid_plan"))
        run.assert_not_called()
        confirm.assert_not_called()

    def test_ordinary_rtl_filename(self):
        plan = '{"action":"save_as","params":{"filename":"تقرير.pdf"}}'
        handler = ActionHandler(lambda _: "applied", lambda _: True)
        self.assertEqual(execute_plan(plan, {"save_as": handler}, lambda *_: True),
                         PlanResult(1, "completed"))
