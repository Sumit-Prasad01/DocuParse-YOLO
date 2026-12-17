"""Unit tests for ONNX INT8 export and Hugging Face Hub push scripts."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import export_onnx_int8  # noqa: E402
import push_to_hf  # noqa: E402


class TestScripts(unittest.TestCase):
    def test_resolve_quant_mode(self) -> None:
        self.assertEqual(export_onnx_int8.resolve_quant_mode("auto", None), "dynamic")
        self.assertEqual(export_onnx_int8.resolve_quant_mode("auto", Path("calib")), "static")
        self.assertEqual(export_onnx_int8.resolve_quant_mode("static", None), "static")
        self.assertEqual(export_onnx_int8.resolve_quant_mode("dynamic", Path("calib")), "dynamic")

    def test_collect_calibration_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            calib_dir = Path(tmp)
            for idx in range(10):
                (calib_dir / f"page_{idx:02d}.jpg").write_bytes(b"img")
            (calib_dir / "ignore.txt").write_text("not-an-image", encoding="utf-8")

            sampled = export_onnx_int8.collect_calibration_images(calib_dir, max_images=4)
            self.assertEqual(len(sampled), 4)
            all_imgs = export_onnx_int8.collect_calibration_images(calib_dir, max_images=50)
            self.assertEqual(len(all_imgs), 10)

        with tempfile.TemporaryDirectory() as empty_tmp:
            with self.assertRaises(FileNotFoundError):
                export_onnx_int8.collect_calibration_images(Path(empty_tmp))

    def test_build_model_card_and_stage_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            weights = tmp_dir / "doclayout_y11s_v1.pt"
            onnx_int8 = tmp_dir / "doclayout_y11s_v1_int8.onnx"
            weights.write_bytes(b"pt-bytes")
            onnx_int8.write_bytes(b"onnx-bytes")

            staging = tmp_dir / "staging"
            push_to_hf.stage_upload_directory(
                staging_dir=staging,
                repo_id="alice/docuparse-yolo11s",
                weights_path=weights,
                onnx_paths=[onnx_int8],
                evals_dir=ROOT / "evals",
                license_id="apache-2.0",
            )

            self.assertTrue((staging / "doclayout_y11s_v1.pt").exists())
            self.assertTrue((staging / "doclayout_y11s_v1_int8.onnx").exists())
            self.assertTrue((staging / "evals" / "eval" / "eval.json").exists())
            self.assertTrue((staging / "evals" / "eval" / "per_class_comparison.png").exists())
            self.assertFalse((staging / "evals" / "eval" / "plots").exists())
            readme = (staging / "README.md").read_text(encoding="utf-8")
            self.assertIn("license: apache-2.0", readme)
            self.assertIn("doclayout_y11s_v1_int8.onnx", readme)
            self.assertIn("0.7315", readme)
            self.assertIn("`Caption`", readme)

    def test_resolve_hf_token_and_parsers(self) -> None:
        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_env_tok"}, clear=False):
            self.assertEqual(push_to_hf.resolve_hf_token(None), "hf_env_tok")
            self.assertEqual(push_to_hf.resolve_hf_token("hf_cli_tok"), "hf_cli_tok")

        with tempfile.TemporaryDirectory() as tmp:
            dotenv = Path(tmp) / ".env"
            dotenv.write_text('# comment\nHF_TOKEN="hf_dotenv_tok"\n', encoding="utf-8")
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(push_to_hf.resolve_hf_token(None, env_file=dotenv), "hf_dotenv_tok")

        exp_args = export_onnx_int8.build_parser().parse_args(["--quant-mode", "dynamic", "--verify"])
        self.assertEqual(exp_args.quant_mode, "dynamic")
        self.assertTrue(exp_args.verify)

        hf_args = push_to_hf.build_parser().parse_args(["--repo-id", "u/m", "--dry-run"])
        self.assertEqual(hf_args.repo_id, "u/m")
        self.assertTrue(hf_args.dry_run)


if __name__ == "__main__":
    unittest.main()
