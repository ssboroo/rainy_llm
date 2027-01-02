import json
import unittest
from scripts.split_chain_eval import split_cases, split_by_actions


class SplitCases(unittest.TestCase):
    def test_order_and_prompt_isolation(self):
        steps = [{"action": a, "params": {}} for a in ["mute", "lock_screen"]]
        train = [{"product": "rainydive", "messages": [{}, {"content": "эх"},
                  {"content": json.dumps({"steps": steps})}]}]

        def case(name, actions):
            return {"id": name, "product": "rainydive", "messages": [{}, {"content": name}],
                    "expected": {"steps": actions}}

        a = case("өөр", steps)
        b = case("урвуу", steps[::-1])
        self.assertEqual(split_cases(train, [a, b]), ([b], [a]))
        with self.assertRaises(ValueError):
            split_cases(train, [case("ЭХ", steps)])
        with self.assertRaises(ValueError):
            split_cases(train, [a, a])

    def test_parameter_only_change(self):
        def volume(level):
            return {"action": "set_volume", "params": {"level": level}}

        mute = {"action": "mute", "params": {}}
        train = [{"product": "rainydive", "messages": [{}, {},
                  {"content": json.dumps({"steps": [volume(45), mute]})}]}]
        changed = {"expected": {"steps": [volume(15), mute]}}
        reversed_order = {"expected": {"steps": [mute, volume(45)]}}
        self.assertEqual(split_by_actions(train, [changed, reversed_order]),
                         ([reversed_order], [changed]))
