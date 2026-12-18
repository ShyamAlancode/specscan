"""Unit tests for Paper 3 edge export, leakage audit, and calibration metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper3_edge_benchmark as p3  # noqa: E402


def test_extract_parent_id_parses_crop_prefix():
    assert p3.extract_parent_id("137_crop00_semi_mature.jpg") == "137"
    assert p3.extract_parent_id("rawripe_Apple_Raw_test_103.jpg") == "rawripe_Apple_Raw_test_103"


def test_compute_ece_perfect_vs_uncalibrated():
    probs_perfect = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    y = np.array([0, 1, 0])
    assert p3.compute_ece(probs_perfect, y) == 0.0

    probs_overconf = np.array([[0.95, 0.05], [0.95, 0.05]])
    y_wrong = np.array([1, 1])
    assert p3.compute_ece(probs_overconf, y_wrong) > 0.9


def test_eval_predictions_binary_rawripe_mapping():
    logits = np.array([
        [5.0, 1.0, 0.0],   # immature
        [0.0, 1.0, 5.0],   # mature
    ])
    y_true = np.array([0, 2])
    res = p3.eval_predictions(logits, y_true, binary_rawripe=True)
    assert res["accuracy"] == 1.0
    assert res["macro_f1"] == 1.0
    assert res["mcc"] == 1.0


def test_exported_onnx_models_exist():
    edge_dir = Path(__file__).resolve().parents[1] / "models" / "edge"
    for arch in ("mobilenet_v3", "efficientnet_b0", "resnet18"):
        assert (edge_dir / f"{arch}_fp32.onnx").exists()
        assert (edge_dir / f"{arch}_int8.onnx").exists()
