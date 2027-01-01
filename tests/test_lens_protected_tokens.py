import unittest

from scripts.build_rainydive_lens_dataset import missing_tokens, protected_tokens


class LensProtectedTokenTests(unittest.TestCase):
    def test_repeated_placeholders_require_matching_count(self):
        self.assertEqual(missing_tokens("Copy %s to %s", "%s-ийг хуул"), ["%s"])

    def test_longer_shortcut_does_not_satisfy_shorter_one(self):
        self.assertEqual(missing_tokens("Save with Ctrl+S", "Ctrl+Shift+S дар"), ["Ctrl+S"])

    def test_reordered_tokens_and_repeated_placeholders_are_preserved(self):
        self.assertEqual(missing_tokens("Copy %s to %s with Ctrl+C", "Ctrl+C дарж %s-ийг %s рүү хуул"), [])

    def test_unique_token_list_stays_compatible(self):
        self.assertEqual(protected_tokens("%s %s {0}"), ["%s", "{0}"])
