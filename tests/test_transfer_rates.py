import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields


class TransferRates(unittest.TestCase):
    def test_bits_vs_bytes(self):
        self.assertFalse(same_fields("Limit: 8 Mbps", "Хязгаар: 8 MBps"))

    def test_rate_vs_size(self):
        self.assertFalse(same_fields("Read: {rate} MiB/s", "Унших: {rate} MiB"))

    def test_swapped_units(self):
        self.assertFalse(same_fields("10 Mbps and 2 Gbps", "10 Gbps ба 2 Mbps"))

    def test_reordered(self):
        self.assertTrue(same_fields("10 Mbps and {n} MB/s", "{n} MB/s ба 10 Mbps"))
