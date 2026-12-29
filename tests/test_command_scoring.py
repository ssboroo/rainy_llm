import unittest

from scripts.eval_rainydive_lens import score


class CommandScoring(unittest.TestCase):
    def result(self, prediction):
        row = {"id": "case", "product": "rainydive",
               "messages": [{}, {"content": "Буцаах"}],
               "expected": {"action": "undo", "params": {}}}
        return score([row], {"case": prediction})["details"][0]

    def test_reject_ambiguous_or_invalid_commands(self):
        single = '{"action":"undo","params":{}}'
        for prediction in [
            single + '{"action":"copy","params":{}}',
            single + " extra",
            '{"action":"copy","action":"undo","params":{}}',
            '{"action":"find","params":{"query":"x","query":"y"}}',
            '{"action":[],"params":{}}',
            '{"action":"scroll","params":{"direction":[]}}',
            '{"steps":[' + single + ',{"action":"invalid","params":{}}]}',
            None,
        ]:
            with self.subTest(prediction=prediction):
                result = self.result(prediction)
                for field in ("json_valid", "action_ok", "exact"):
                    self.assertFalse(result[field])

    def test_ordered_steps_are_not_one_action(self):
        result = self.result('{"steps":[{"action":"undo","params":{}},'
                             '{"action":"copy","params":{}}]}')
        self.assertTrue(result["json_valid"])
        self.assertFalse(result["action_ok"])
        self.assertFalse(result["exact"])
        self.assertTrue(self.result(' {"params":{},"action":"undo"} ')["exact"])
