"""Unit tests for configuration, environment resolution, and CLI argument parsing."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from docuparse.cli import evaluate as cli_evaluate
from docuparse.cli import prepare as cli_prepare
from docuparse.cli import train as cli_train
from docuparse.config import CLASSES, COLORS, EvalConfig, TrainConfig
from docuparse.env import disable_external_loggers, resolve_paths, select_eval_device, select_train_device


class TestConfigAndEnv(unittest.TestCase):
    def test_classes_and_colors_match(self) -> None:
        self.assertEqual(len(CLASSES), 11)
        for cls_name in CLASSES:
            self.assertIn(cls_name, COLORS)

    def test_device_selection(self) -> None:
        self.assertEqual(select_train_device(2), [0, 1])
        self.assertEqual(select_train_device(1), 0)
        self.assertEqual(select_train_device(0), "cpu")
        self.assertEqual(select_eval_device(2), 0)
        self.assertEqual(select_eval_device(0), "cpu")

    def test_resolve_paths_local(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(Path, "exists", return_value=False):
                paths = resolve_paths(work_dir=root, for_eval=False)
            self.assertFalse(paths.is_kaggle)
            self.assertEqual(paths.work_dir, root)
            self.assertEqual(paths.data_dir, root / "data" / "doclaynet")
            self.assertEqual(paths.runs_dir, root / "runs")
            self.assertEqual(paths.bundle_dir, root / "output_bundle")

    def test_disable_external_loggers_sets_env(self) -> None:
        disable_external_loggers()
        self.assertEqual(os.environ.get("WANDB_DISABLED"), "true")
        self.assertEqual(os.environ.get("WANDB_MODE"), "disabled")
        self.assertEqual(os.environ.get("TOKENIZERS_PARALLELISM"), "false")

    def test_train_and_eval_config_defaults(self) -> None:
        tcfg = TrainConfig()
        self.assertEqual(tcfg.custom_model_name, "doclayout_y11s_v1")
        self.assertEqual(tcfg.augmentations["fliplr"], 0.0)
        self.assertEqual(tcfg.augmentations["flipud"], 0.0)
        self.assertEqual(tcfg.augmentations["degrees"], 0.0)

        ecfg = EvalConfig()
        self.assertEqual(ecfg.test_mode, "subset")
        self.assertTrue(ecfg.include_public_baseline)

        root = Path(__file__).resolve().parents[1]
        loaded_train = TrainConfig.from_yaml(root / "configs" / "train.yaml")
        self.assertEqual(loaded_train.data_mode, "half")
        loaded_eval = EvalConfig.from_yaml(root / "configs" / "eval.yaml")
        self.assertEqual(loaded_eval.test_mode, "subset")

    def test_cli_parsers_and_overrides(self) -> None:
        p_args = cli_prepare.build_parser().parse_args(["--mode", "subset", "--test-only"])
        self.assertEqual(p_args.mode, "subset")
        self.assertTrue(p_args.test_only)

        t_args = cli_train.build_parser().parse_args(["--epochs", "10", "--name", "exp1", "--export-onnx"])
        tcfg = cli_train._apply_overrides(TrainConfig(), t_args)
        self.assertEqual(tcfg.epochs, 10)
        self.assertEqual(tcfg.custom_model_name, "exp1")
        self.assertTrue(tcfg.export_onnx)

        e_args = cli_evaluate.build_parser().parse_args(
            ["--test-mode", "full", "--model", "m1=/tmp/m1.pt", "--no-baseline"]
        )
        ecfg = cli_evaluate._apply_overrides(EvalConfig(), e_args)
        self.assertEqual(ecfg.test_mode, "full")
        self.assertEqual(ecfg.models, {"m1": "/tmp/m1.pt"})
        self.assertFalse(ecfg.include_public_baseline)


if __name__ == "__main__":
    unittest.main()
