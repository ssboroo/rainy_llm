import unittest
from unittest.mock import Mock

from scripts.execute_rainydive_plan import ActionHandler, PlanResult, execute_plan


class RetryApproval(unittest.TestCase):
    def test_approval_is_per_attempt(self):
        plan = '{"steps":[{"action":"mute","params":{}},{"action":"unmute","params":{}}]}'
        for approved in (False, True):
            with self.subTest(approved=approved):
                confirm = Mock(side_effect=[True, approved])
                run = Mock(side_effect=["retryable_no_effect", "applied"])
                verify = Mock(return_value=True)
                later = Mock(return_value="applied")
                handlers = {
                    "mute": ActionHandler(run, verify, requires_confirmation=True, retry_safe=True),
                    "unmute": ActionHandler(later, lambda _: True, requires_confirmation=False),
                }
                result = execute_plan(plan, handlers, confirm)
                expected = PlanResult(2, "completed") if approved else PlanResult(0, "confirmation_required")
                self.assertEqual(result, expected)
                self.assertEqual(confirm.call_count, 2)
                self.assertEqual(run.call_count, 1 + approved)
                self.assertEqual(verify.call_count, int(approved))
                self.assertEqual(later.call_count, int(approved))
