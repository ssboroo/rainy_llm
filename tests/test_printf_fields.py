import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class PrintfFields(unittest.TestCase):
    def test_implicit_arguments_keep_order(self):
        for source, target in [
            ("%s: %d", "%d: %s"), ("%d %.1f%%", "%.1f%% %d"),
            ("%02d:%s", "%s:%02d"), ("%08d", "%08s"),
            ("%s: %%s %d", "%d: %%s %s"),
        ]:
            with self.subTest(source=source):
                self.assertFalse(same_fields(source, target))

    def test_explicit_and_escaped(self):
        self.assertTrue(same_fields("%1$s %2$d", "%2$d %1$s"))
        self.assertTrue(same_fields("%(name)s %(value)d", "%(value)d %(name)s"))
        self.assertTrue(same_fields("%%s %d", "%d %%s"))
