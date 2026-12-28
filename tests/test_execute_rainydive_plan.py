import json
import unittest
from unittest.mock import Mock

from scripts.execute_rainydive_plan import ActionHandler, PlanResult, execute_plan


def plan(*actions):
    steps = [{"action": action, "params": {}} for action in actions]
    return json.dumps(steps[0] if len(steps) == 1 else {"steps": steps})


class ExecuteRainyDivePlanTest(unittest.TestCase):
    def test_preflights_all_steps_before_execution(self):
        run = Mock(return_value="applied")
        handlers = {"mute": ActionHandler(run, Mock(return_value=True), False)}
        self.assertEqual(execute_plan(plan("mute", "unmute"), handlers), PlanResult(0, "unsupported_action"))
        run.assert_not_called()

    def test_requires_confirmation_for_shutdown_even_if_handler_opts_out(self):
        run = Mock(return_value="applied")
        handlers = {"shutdown": ActionHandler(run, Mock(return_value=True), False)}
        self.assertEqual(execute_plan(plan("shutdown"), handlers), PlanResult(0, "confirmation_required"))
        run.assert_not_called()
        self.assertEqual(execute_plan(plan("shutdown"), handlers, lambda *_: True), PlanResult(1, "completed"))

    def test_retries_only_when_handler_reports_no_effect(self):
        run = Mock(side_effect=["retryable_no_effect", "applied"])
        verify = Mock(return_value=True)
        handlers = {"mute": ActionHandler(run, verify, False, True)}
        self.assertEqual(execute_plan(plan("mute"), handlers), PlanResult(1, "completed"))
        self.assertEqual(run.call_count, 2)
        verify.assert_called_once_with({})

    def test_stops_on_unverified_result_without_retry(self):
        run = Mock(return_value="applied")
        later = Mock()
        handlers = {
            "mute": ActionHandler(run, Mock(return_value=False), False, True),
            "unmute": ActionHandler(later, Mock(return_value=True), False),
        }
        self.assertEqual(execute_plan(plan("mute", "unmute"), handlers), PlanResult(0, "verification_failed"))
        run.assert_called_once_with({})
        later.assert_not_called()

    def test_exception_does_not_retry(self):
        run = Mock(side_effect=TimeoutError)
        handlers = {"mute": ActionHandler(run, Mock(return_value=True), False, True)}
        self.assertEqual(execute_plan(plan("mute"), handlers), PlanResult(0, "handler_error"))
        run.assert_called_once_with({})

    def test_malformed_later_step_never_runs_first_step(self):
        run = Mock()
        handlers = {"mute": ActionHandler(run, Mock(), False)}
        for malformed in [
            '{"action": [], "params": {}}',
            '{"action": "mute", "action": "mute", "params": {}}',
            '{"action": "set_volume", "params": {"level": 5, "level": 95}}',
            '{"action": "snap_window", "params": {"side": []}}',
        ]:
            with self.subTest(step=malformed):
                raw = '{"steps": [' + plan("mute") + ', ' + malformed + ']}'
                self.assertEqual(execute_plan(raw, handlers), PlanResult(0, "invalid_plan"))
        run.assert_not_called()

    def test_retry_budget_and_risky_action(self):
        for action, attempts in [("mute", 2), ("shutdown", 1)]:
            with self.subTest(action=action):
                run = Mock(return_value="retryable_no_effect")
                verify = Mock()
                handlers = {action: ActionHandler(run, verify, False, True)}
                result = execute_plan(plan(action), handlers, lambda *_: True)
                self.assertEqual(result, PlanResult(0, "action_failed"))
                self.assertEqual(run.call_count, attempts)
                verify.assert_not_called()
