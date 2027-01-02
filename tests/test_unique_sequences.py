import unittest
from scripts.split_chain_eval import unique_sequences


class UniqueSequences(unittest.TestCase):
    def test_keep_order_and_separate_variants(self):
        def case(level):
            return {"expected": {"steps": [
                {"action": "set_volume", "params": {"level": level}},
                {"action": "mute", "params": {}}
            ]}}
        first, variant, reverse = case(15), case(20), case(15)
        reverse["expected"]["steps"].reverse()
        self.assertEqual(unique_sequences([first, variant, reverse, first]),
                         ([first, reverse], [variant, first]))
