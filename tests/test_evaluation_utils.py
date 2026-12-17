"""Unit tests for IoU math, model name sanitization, and report formatting."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from docuparse.config import CLASSES
from docuparse.evaluation.analysis import box_iou
from docuparse.evaluation.evaluator import sanitize_model_name, write_eval_reports


class TestEvaluationUtils(unittest.TestCase):
    def test_box_iou(self) -> None:
        self.assertAlmostEqual(box_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(box_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)
        self.assertAlmostEqual(box_iou([0, 0, 10, 10], [5, 0, 15, 10]), 50.0 / 150.0)
        self.assertAlmostEqual(box_iou([0, 0, 0, 0], [0, 0, 10, 10]), 0.0)

    def test_sanitize_model_name(self) -> None:
        self.assertEqual(
            sanitize_model_name("yolov11s-doclaynet (baseline)"),
            "yolov11s-doclaynet__baseline_",
        )

    def test_write_eval_reports(self) -> None:
        sample = {
            "doclayout_y11s_v1": {
                "weights": "a.pt",
                "mAP50-95": 0.7315,
                "mAP50": 0.8847,
                "mAP75": 0.8033,
                "precision": 0.8784,
                "recall": 0.815,
                "per_class_mAP50-95": {c: 0.7 for c in CLASSES},
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            json_path, md_path = write_eval_reports(sample, Path(tmp))
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["doclayout_y11s_v1"]["mAP50-95"], 0.7315)
            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("| **mAP50-95 (all)** | **0.732** |", md_text)
            self.assertIn("| Caption | 0.700 |", md_text)


if __name__ == "__main__":
    unittest.main()
