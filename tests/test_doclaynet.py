"""Unit tests for DocLayNet shard planning, YOLO conversion, and label loading."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from docuparse.data.doclaynet import (
    build_plan,
    build_test_plan,
    convert_bboxes_to_yolo,
    summarize_test_categories,
    write_data_yaml,
)
from docuparse.data.visualize import load_gt_boxes


class TestDocLayNetData(unittest.TestCase):
    def test_build_plan_modes(self) -> None:
        sub = build_plan("subset")
        self.assertEqual(len(sub["train"][0]), 9)
        self.assertEqual(sub["val"][1], 3)

        half = build_plan("half")
        self.assertEqual(len(half["train"][0]), 36)
        self.assertEqual(len(half["test"][0]), 6)

        full = build_plan("full")
        self.assertEqual(len(full["train"][0]), 72)
        self.assertEqual(full["val"][1], 1)

        with self.assertRaises(ValueError):
            build_plan("invalid")

    def test_build_test_plan(self) -> None:
        self.assertEqual(len(build_test_plan("subset")["test"][0]), 3)
        self.assertEqual(len(build_test_plan("full")["test"][0]), 6)
        with self.assertRaises(ValueError):
            build_test_plan("invalid")

    def test_convert_bboxes_to_yolo_and_roundtrip(self) -> None:
        lines = convert_bboxes_to_yolo(
            bboxes=[(10.0, 20.0, 40.0, 60.0), (0.0, 0.0, 0.0, 10.0), (-5.0, 0.0, 20.0, 20.0)],
            category_ids=[9, 1, 10],
            width=100,
            height=200,
        )
        self.assertEqual(len(lines), 2)
        # First box: category 9 -> class 8, cx=0.3, cy=0.25, w=0.4, h=0.3
        self.assertEqual(lines[0], "8 0.300000 0.250000 0.400000 0.300000")

        with tempfile.TemporaryDirectory() as tmp:
            lbl = Path(tmp) / "sample.txt"
            lbl.write_text("\n".join(lines), encoding="utf-8")
            loaded = load_gt_boxes(lbl, 100, 200)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0][0], 8)
            self.assertAlmostEqual(loaded[0][1][0], 10.0, places=3)
            self.assertAlmostEqual(loaded[0][1][1], 20.0, places=3)
            self.assertAlmostEqual(loaded[0][1][2], 50.0, places=3)
            self.assertAlmostEqual(loaded[0][1][3], 80.0, places=3)

    def test_write_data_yaml_and_category_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            yaml_path = write_data_yaml(data_dir)
            content = yaml_path.read_text(encoding="utf-8")
            self.assertIn(f"path: {data_dir.resolve()}", content)
            self.assertIn("0: Caption", content)
            self.assertIn("10: Title", content)

            test_img_dir = data_dir / "images" / "test"
            test_img_dir.mkdir(parents=True)
            for fname in (
                "financial_reports_abc123.jpg",
                "financial_reports_def456.jpg",
                "patents_999aaa.jpg",
            ):
                (test_img_dir / fname).write_bytes(b"jpg")

            summary = summarize_test_categories(data_dir)
            self.assertEqual(summary, {"financial_reports": 2, "patents": 1})


if __name__ == "__main__":
    unittest.main()
