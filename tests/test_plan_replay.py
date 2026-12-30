"""Exercise ordered plans with fake handlers, including every failure position."""
import json
from pathlib import Path
import unittest

from scripts.execute_rainydive_plan import ActionHandler, PlanResult, execute_plan, LOW_RISK


class PlanReplay(unittest.TestCase):
    def replay(self, plan):
        steps = [(s["action"], s["params"]) for s in plan["steps"]]
        self.check_retries(plan, steps)
        scenarios = [("completed", len(steps))]
        for i, (action, _) in enumerate(steps):
            scenarios.extend([("verification_failed", i), ("action_failed", i)])
            if action not in LOW_RISK:
                scenarios.append(("confirmation_required", i))
        for status, position in scenarios:
            with self.subTest(status=status, position=position):
                executed, verified, approved = [], [], []

                def confirm(action, params):
                    approved.append((action, params))
                    return not (status == "confirmation_required" and len(executed) == position)

                def run(action, params):
                    executed.append((action, params))
                    if status == "action_failed" and len(executed) == position + 1:
                        return "failed"
                    return "applied"

                def verify(action, params):
                    verified.append((action, params))
                    return not (status == "verification_failed" and len(verified) == position + 1)

                handlers = {a: ActionHandler(lambda p, a=a: run(a, p),
                                             lambda p, a=a: verify(a, p),
                                             requires_confirmation=False, retry_safe=True)
                            for a, _ in steps}
                result = execute_plan(json.dumps(plan), handlers, confirm)
                self.assertEqual(result, PlanResult(position, status))
                self.assertEqual(executed, steps[:position + (status in ("action_failed", "verification_failed"))])
                self.assertEqual(verified, steps[:position + (status == "verification_failed")])
                self.assertEqual(approved, [s for s in steps[:position + 1] if s[0] not in LOW_RISK])

    def test_repeated_action_with_distinct_parameters(self):
        self.replay({"steps": [
            {"action": "set_volume", "params": {"level": 17}},
            {"action": "save", "params": {}},
            {"action": "set_volume", "params": {"level": 51}},
            {"action": "close_window", "params": {}},
        ]})

    def test_available_chain_batches(self):
        root = Path(__file__).resolve().parents[1] / "evaluation"
        files = sorted(root.glob("rainydive_chain_eval*.jsonl"))
        if not files:
            self.skipTest("Chain evaluation batches not in this checkout")
        for path in files:
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                with self.subTest(case=row["id"]):
                    self.replay(row["expected"])

    def check_retries(self, plan, steps):
        for index, (action, _) in enumerate(steps):
            for enabled, persistent in [(False, False), (True, False), (True, True)]:
                with self.subTest(step=index, retry=enabled, persistent=persistent):
                    calls, checks, prompts = [], [], []
                    permitted = enabled and action in LOW_RISK
                    recovered = permitted and not persistent

                    def run(name, params):
                        calls.append((name, params))
                        if len(checks) == index and (persistent or len(calls) == index + 1):
                            return "retryable_no_effect"
                        return "applied"

                    def verify(name, params):
                        checks.append((name, params))
                        return True

                    def confirm(name, params):
                        prompts.append((name, params))
                        return True

                    handlers = {name: ActionHandler(
                        lambda p, name=name: run(name, p),
                        lambda p, name=name: verify(name, p),
                        requires_confirmation=False, retry_safe=enabled,
                    ) for name, _ in steps}
                    result = execute_plan(json.dumps(plan), handlers, confirm)
                    prefix = steps if recovered else steps[:index + 1]
                    expected = list(prefix)
                    if permitted:
                        expected.insert(index, steps[index])
                    self.assertEqual(calls, expected)
                    self.assertEqual(checks, steps if recovered else steps[:index])
                    self.assertEqual(prompts, [s for s in prefix if s[0] not in LOW_RISK])
                    self.assertEqual(result, PlanResult(len(steps), "completed") if recovered
                                     else PlanResult(index, "action_failed"))

    def test_training_chains_with_fake_handlers(self):
        root = Path(__file__).resolve().parents[1] / "datasets"
        files = [root / "rainydive_lens_sft.jsonl"]
        files.extend(sorted(root.glob("rainydive_chain_sft*.jsonl")))
        files.extend(sorted(root.glob("rainydive_lens_expansion_*.jsonl")))
        for path in files:
            seen = set()
            with path.open(encoding="utf-8") as stream:
                for number, line in enumerate(stream, 1):
                    row = json.loads(line)
                    if row["product"] != "rainydive":
                        continue
                    plan = json.loads(row["messages"][2]["content"])
                    key = json.dumps(plan, sort_keys=True)
                    if "steps" in plan and key not in seen:
                        seen.add(key)
                        with self.subTest(batch=path.name, line=number):
                            self.replay(plan)
            if path.name.startswith("rainydive_chain_sft"):
                self.assertTrue(seen, path.name)
