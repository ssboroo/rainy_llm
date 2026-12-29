import json
import unittest
from scripts.split_chain_eval import split_cases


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
