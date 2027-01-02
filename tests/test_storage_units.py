import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class StorageUnits(unittest.TestCase):
    def test_changed_scale(self):
        self.assertFalse(same_fields("Free 5 GiB", "5 MiB сул"))

    def test_lost_unit(self):
        self.assertFalse(same_fields("Limit {size} KiB", "Хязгаар {size}"))

    def test_swapped(self):
        self.assertFalse(same_fields("1 TiB and 2 TB", "1 TB ба 2 TiB"))

    def test_reorder(self):
        self.assertTrue(same_fields("5 GiB or 2 MiB", "2 MiB эсвэл 5 GiB"))
