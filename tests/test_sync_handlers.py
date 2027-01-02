import unittest
from unittest.mock import Mock

from scripts.execute_rainydive_plan import ActionHandler, PlanResult, execute_plan

PLAN = '{"steps":[{"action":"mute","params":{}},{"action":"save","params":{}}]}'


async def coroutine(*args):
    return True


class AsyncAdapter:
    async def __call__(self, params):
        return "applied"


def generator(params):
    yield "applied"


class SyncHandlers(unittest.TestCase):
    def test_incompatible_later_handler_prevents_first_action(self):
        run = Mock(return_value="applied")
        first = ActionHandler(run, lambda _: True, False, True)
        for bad in (coroutine, AsyncAdapter(), generator):
            for last in (ActionHandler(bad, first.verify), ActionHandler(run, bad)):
                with self.subTest(last=last):
                    result = execute_plan(PLAN, {"mute": first, "save": last}, lambda *_: True)
                    self.assertEqual(result, PlanResult(0, "invalid_handler"))
                    run.assert_not_called()

    def test_async_confirmation_cannot_start_plan(self):
        run = Mock(return_value="applied")
        handler = ActionHandler(run, lambda _: True, False)
        result = execute_plan(PLAN, {"mute": handler, "save": handler}, coroutine)
        self.assertEqual(result, PlanResult(0, "confirmation_required"))
        run.assert_not_called()
