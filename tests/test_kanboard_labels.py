import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    from prepare_rainy_sft import same_fields, training_plan


class BoardLabels(unittest.TestCase):
    def test_task_id(self):
        self.assertTrue(same_fields("Kanboard: Task Id %d", "Kanboard дээрх ажлын ID %d"))
        self.assertFalse(same_fields("Task Id %d", "Ажил %d"))
        self.assertTrue(same_fields("Task Ideas", "Ажлын санаанууд"))

    def test_board_name(self):
        for replacement in ("", "kanboard", "Kanboard Kanboard"):
            self.assertFalse(same_fields("Open Kanboard", replacement + " нээх"))
