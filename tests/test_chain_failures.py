import unittest
import json
from scripts.execute_rainydive_plan import ActionHandler, execute_plan


class ChainFailures(unittest.TestCase):
    def test_stop_after_verified_prefix(self):
        actions = ["mute", "set_volume", "close_window", "unmute"]
        plan = json.dumps({"steps": [
            {"action": a, "params": {"level": 42} if a == "set_volume" else {}}
            for a in actions
        ]})
        for status, count, trace in [
            ("action_failed", 1, ["mute", "set_volume", "set_volume"]),
            ("verification_failed", 1, ["mute", "set_volume"]),
            ("confirmation_required", 2, ["mute", "set_volume"]),
            ("completed", 4, actions),
        ]:
            with self.subTest(status=status):
                calls, prompts = [], []

                def run(a):
                    calls.append(a)
                    if a == "set_volume" and status == "action_failed":
                        return "retryable_no_effect"
                    return "applied"

                def confirm(a, params):
                    prompts.append(a)
                    return status == "completed"

                handlers = {a: ActionHandler(
                    lambda p, a=a: run(a),
                    lambda p, a=a: a != "set_volume" or status != "verification_failed",
                    requires_confirmation=False, retry_safe=True,
                ) for a in actions}
                result = execute_plan(plan, handlers, confirm)
                self.assertEqual((result.status, result.completed), (status, count))
                self.assertEqual(calls, trace)
                self.assertEqual(prompts, ["close_window"] if count >= 2 else [])


    def test_invalid_later_handler_blocks_entire_plan(self):
        calls = []
        plan = json.dumps({"steps": [{"action": a, "params": {}}
                                     for a in ("mute", "unmute")]})
        good = ActionHandler(lambda p: calls.append(p) or "applied", lambda p: True, False)
        for bad in (ActionHandler(None, good.verify),
                    ActionHandler(good.run, None),
                    ActionHandler(good.run, good.verify, None),
                    ActionHandler(good.run, good.verify, False, "false")):
            with self.subTest(handler=bad):
                result = execute_plan(plan, {"mute": good, "unmute": bad})
                self.assertEqual((result.completed, result.status), (0, "invalid_handler"))
                self.assertEqual(calls, [])
