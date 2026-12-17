"""Unit tests for checkpoint discovery and SHA-256 deduplication."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from docuparse.config import EvalConfig
from docuparse.evaluation.discovery import discover_checkpoints, resolve_models, sha256_file


class TestDiscovery(unittest.TestCase):
    def test_discover_checkpoints_skips_and_deduplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "yolo11s.pt").write_bytes(b"base")
            (root / "last.pt").write_bytes(b"last")
            (root / "epoch5.pt").write_bytes(b"ep5")

            run_a = root / "exp_a" / "weights"
            run_b = root / "exp_b" / "weights"
            run_a.mkdir(parents=True)
            run_b.mkdir(parents=True)

            (run_a / "best.pt").write_bytes(b"weights-v1")
            # Exact duplicate should be deduplicated via SHA-256
            (run_b / "best.pt").write_bytes(b"weights-v1")
            (root / "doclayout_y11s_v1.pt").write_bytes(b"weights-v2")

            found = discover_checkpoints([root])
            names = [p.name for p in found]
            self.assertEqual(len(found), 2)
            self.assertIn("doclayout_y11s_v1.pt", names)
            self.assertIn("best.pt", names)
            self.assertEqual(sha256_file(run_a / "best.pt"), sha256_file(run_b / "best.pt"))

    def test_resolve_models_labels_and_empty_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights_dir = root / "my_run" / "weights"
            weights_dir.mkdir(parents=True)
            (weights_dir / "best.pt").write_bytes(b"trained")

            cfg = EvalConfig(include_public_baseline=False)
            models = resolve_models(cfg, search_roots=[root])
            self.assertEqual(list(models.keys()), ["my_run"])

        with tempfile.TemporaryDirectory() as empty_tmp:
            cfg = EvalConfig(include_public_baseline=False)
            with self.assertRaises(RuntimeError):
                resolve_models(cfg, search_roots=[Path(empty_tmp)])


if __name__ == "__main__":
    unittest.main()
