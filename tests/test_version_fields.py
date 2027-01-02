import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class VersionFields(unittest.TestCase):
    def test_patch_swap(self):
        self.assertFalse(same_fields("v1.2.3 and v2.4.5", "v1.2.5 ба v2.4.3"))

    def test_build_swap(self):
        self.assertFalse(same_fields("1.0.2.7 or 2.0.3.8", "1.0.3.8 эсвэл 2.0.2.7"))

    def test_reorder(self):
        self.assertTrue(same_fields("v1.2.3 and v2.4.5", "v2.4.5 ба v1.2.3"))
