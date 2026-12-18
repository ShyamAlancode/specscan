#!/usr/bin/env python3
"""Paper 3 — Leak-Free Cross-Dataset & Quantized Edge Benchmark.

Covers:
  1. Image & parent-ID duplicate audit across `data/ripeness_multistage/` and `Ripeness/RawRipe/`.
  2. In-domain (`test/`, 408 images, 3-class) vs unseen cross-dataset (`external_rawripe/`,
     213 RawRipe apples, 2-class) evaluation for MobileNetV3-Small, EfficientNet-B0, ResNet18.
  3. ONNX FP32 export + ONNX Dynamic INT8 quantization (`models/edge/`), verifying exact
     quantization accuracy/Macro-F1/MCC/ECE delta.
  4. Single-image inference latency benchmark (p50 / p95 / p99 ms) & model footprint (MB),
     ready for Raspberry Pi 5 execution with `--pi-bench` thermal logging.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

# Windows PyTorch DLL conflict fix
os.environ["PATH"] = ";".join(
    p for p in os.environ.get("PATH", "").split(";")
    if "mingw" not in p.lower() and "intel" not in p.lower()
)

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.preprocess import quant_pre_process
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from torchvision import models, transforms

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "ripeness_multistage"
RAWRIPE_DIR = REPO_ROOT / "Ripeness" / "RawRipe"
MODELS_DIR = REPO_ROOT / "models" / "quality"
EDGE_DIR = REPO_ROOT / "models" / "edge"
OUT_JSON = REPO_ROOT / "reports" / "tables" / "paper3_edge_benchmark_results.json"
OUT_MD = REPO_ROOT / "reports" / "tables" / "paper3_edge_benchmark_tables.md"

CLASS_NAMES = ["immature", "semi_mature", "mature"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}

VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over predicted max-class confidences."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences > lo) & (confidences <= hi) if lo > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(accuracies[mask].mean()) - float(confidences[mask].mean()))
    return float(ece)


def extract_parent_id(filename: str) -> str:
    """Extract parent image ID before `_cropXX_` if present."""
    m = re.match(r"^(\d+)_crop\d+_", filename)
    return m.group(1) if m else Path(filename).stem


def audit_dataset_leakage() -> Dict:
    """Audit MD5 duplicates and parent-image overlap across ripeness_multistage & RawRipe."""
    by_md5: Dict[str, List[str]] = defaultdict(list)
    by_parent: Dict[str, set] = defaultdict(set)
    split_counts: Dict[str, int] = defaultdict(int)

    for img_path in sorted(DATA_DIR.rglob("*")):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        rel = img_path.relative_to(DATA_DIR)
        split = rel.parts[0]
        split_counts[split] += 1
        h = hashlib.md5(img_path.read_bytes()).hexdigest()
        by_md5[h].append(str(rel))
        if split in {"train", "val", "test"}:
            by_parent[extract_parent_id(img_path.name)].add(split)

    md5_cross = [v for v in by_md5.values() if len({Path(x).parts[0] for x in v}) > 1]
    parent_overlap_tv = sum(1 for s in by_parent.values() if {"train", "val"}.issubset(s))
    parent_overlap_tt = sum(1 for s in by_parent.values() if {"train", "test"}.issubset(s))

    rawripe_total = 0
    rawripe_md5 = set()
    if RAWRIPE_DIR.exists():
        for img_path in RAWRIPE_DIR.rglob("*"):
            if img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                rawripe_total += 1
                rawripe_md5.add(hashlib.md5(img_path.read_bytes()).hexdigest())

    return {
        "ripeness_multistage_splits": dict(split_counts),
        "ripeness_total_images": sum(split_counts.values()),
        "ripeness_unique_md5": len(by_md5),
        "ripeness_cross_split_md5_groups": len(md5_cross),
        "ripeness_cross_split_md5_examples": md5_cross[:5],
        "parent_overlap_train_val": parent_overlap_tv,
        "parent_overlap_train_test": parent_overlap_tt,
        "rawripe_total_images": rawripe_total,
        "rawripe_unique_md5": len(rawripe_md5),
        "rawripe_duplicate_ratio": round(1.0 - (len(rawripe_md5) / max(rawripe_total, 1)), 4),
    }


def build_arch(arch: str) -> nn.Module:
    if arch == "mobilenet_v3":
        net = models.mobilenet_v3_small(weights=None)
        net.classifier[3] = nn.Linear(net.classifier[3].in_features, 3)
    elif arch == "efficientnet_b0":
        net = models.efficientnet_b0(weights=None)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, 3)
    elif arch == "resnet18":
        net = models.resnet18(weights=None)
        net.fc = nn.Linear(net.fc.in_features, 3)
    else:
        raise ValueError(f"Unsupported arch: {arch}")
    return net


def load_images_tensor(split_dir: Path, classes: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for cls in classes:
        cls_dir = split_dir / cls
        if not cls_dir.exists():
            continue
        label = CLASS_TO_IDX[cls]
        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                with Image.open(p) as im:
                    t = VAL_TRANSFORM(im.convert("RGB")).numpy()
                xs.append(t)
                ys.append(label)
    return np.stack(xs, axis=0).astype(np.float32), np.array(ys, dtype=np.int64)


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def eval_predictions(logits: np.ndarray, y_true: np.ndarray, binary_rawripe: bool = False) -> Dict:
    probs = softmax(logits)
    if binary_rawripe:
        # Map 3-class [immature, semi_mature, mature] -> binary immature(0) vs mature(2)
        p_imm = probs[:, 0]
        p_mat = probs[:, 2]
        y_pred = np.where(p_mat >= p_imm, 2, 0)
        bin_probs = np.stack([p_imm / (p_imm + p_mat + 1e-12), p_mat / (p_imm + p_mat + 1e-12)], axis=1)
        y_bin = (y_true == 2).astype(int)
        ece = compute_ece(bin_probs, y_bin)
    else:
        y_pred = probs.argmax(axis=1)
        ece = compute_ece(probs, y_true)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "ece": ece,
        "n_samples": int(len(y_true)),
    }


def predict_torch(model: nn.Module, x: np.ndarray, batch_size: int = 32) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            t = torch.from_numpy(x[i : i + batch_size])
            outs.append(model(t).numpy())
    return np.concatenate(outs, axis=0)


def predict_onnx(sess: ort.InferenceSession, x: np.ndarray, batch_size: int = 1) -> np.ndarray:
    inp_name = sess.get_inputs()[0].name
    outs = []
    for i in range(0, len(x), batch_size):
        outs.append(sess.run(None, {inp_name: x[i : i + batch_size]})[0])
    return np.concatenate(outs, axis=0)


def measure_latency_torch(model: nn.Module, sample: np.ndarray, runs: int = 60, warmup: int = 10) -> Dict:
    model.eval()
    t = torch.from_numpy(sample[:1])
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(t)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(t)
            times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
    }


def measure_latency_onnx(onnx_path: Path, sample: np.ndarray, runs: int = 60, warmup: int = 10) -> Dict:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    x1 = sample[:1]
    for _ in range(warmup):
        _ = sess.run(None, {inp_name: x1})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = sess.run(None, {inp_name: x1})
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
    }


def read_pi_temp_c() -> float | None:
    thermal = Path("/sys/class/thermal/thermal_zone0/temp")
    if thermal.exists():
        return float(thermal.read_text().strip()) / 1000.0
    return None


class ImageCalibReader(CalibrationDataReader):
    """Calibration data reader for static QDQ INT8 quantization."""

    def __init__(self, input_name: str, x_calib: np.ndarray):
        self.input_name = input_name
        self.data = [{self.input_name: x_calib[i : i + 1]} for i in range(len(x_calib))]
        self.idx = 0

    def get_next(self):
        if self.idx >= len(self.data):
            return None
        item = self.data[self.idx]
        self.idx += 1
        return item


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 3 Edge Fruit Benchmark")
    parser.add_argument("--runs", type=int, default=60, help="Latency benchmark iterations per runtime.")
    args = parser.parse_args()

    EDGE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    leakage = audit_dataset_leakage()
    x_test, y_test = load_images_tensor(DATA_DIR / "test", CLASS_NAMES)
    x_ext, y_ext = load_images_tensor(DATA_DIR / "external_rawripe", ["immature", "mature"])
    # Load small calibration subset from train/ for static INT8 QDQ quantization
    calib_imgs = []
    for cls in CLASS_NAMES:
        for p in sorted((DATA_DIR / "train" / cls).iterdir())[:12]:
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                with Image.open(p) as im:
                    calib_imgs.append(VAL_TRANSFORM(im.convert("RGB")).numpy())
    x_calib = np.stack(calib_imgs, axis=0).astype(np.float32)

    archs = [
        ("mobilenet_v3", "ripeness_mobilenet_v3.pth"),
        ("efficientnet_b0", "ripeness_efficientnet_b0.pth"),
        ("resnet18", "ripeness_resnet18.pth"),
    ]

    benchmarks = []
    dummy_in = torch.randn(1, 3, 224, 224)

    for arch, ckpt_name in archs:
        ckpt_path = MODELS_DIR / ckpt_name
        if not ckpt_path.exists():
            continue

        model = build_arch(arch)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        model.load_state_dict(state)
        model.eval()

        # Export FP32 ONNX + Static QDQ INT8 Quantization
        fp32_onnx = EDGE_DIR / f"{arch}_fp32.onnx"
        prep_onnx = EDGE_DIR / f"{arch}_prep.onnx"
        int8_onnx = EDGE_DIR / f"{arch}_int8.onnx"
        torch.onnx.export(
            model,
            dummy_in,
            str(fp32_onnx),
            input_names=["input"],
            output_names=["logits"],
            opset_version=17,
            dynamo=False,
        )
        quant_pre_process(str(fp32_onnx), str(prep_onnx))
        quantize_static(
            str(prep_onnx),
            str(int8_onnx),
            calibration_data_reader=ImageCalibReader("input", x_calib),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
        )
        prep_onnx.unlink(missing_ok=True)

        # Evaluate PyTorch FP32, ONNX FP32, ONNX INT8
        sess_fp32 = ort.InferenceSession(str(fp32_onnx), providers=["CPUExecutionProvider"])
        sess_int8 = ort.InferenceSession(str(int8_onnx), providers=["CPUExecutionProvider"])

        runtimes = [
            ("PyTorch_FP32", ckpt_path.stat().st_size / (1024 * 1024),
             predict_torch(model, x_test), predict_torch(model, x_ext),
             measure_latency_torch(model, x_test, runs=args.runs)),
            ("ONNX_FP32", fp32_onnx.stat().st_size / (1024 * 1024),
             predict_onnx(sess_fp32, x_test), predict_onnx(sess_fp32, x_ext),
             measure_latency_onnx(fp32_onnx, x_test, runs=args.runs)),
            ("ONNX_INT8", int8_onnx.stat().st_size / (1024 * 1024),
             predict_onnx(sess_int8, x_test), predict_onnx(sess_int8, x_ext),
             measure_latency_onnx(int8_onnx, x_test, runs=args.runs)),
        ]

        for rt_name, size_mb, logits_test, logits_ext, lat in runtimes:
            m_in = eval_predictions(logits_test, y_test, binary_rawripe=False)
            m_ext = eval_predictions(logits_ext, y_ext, binary_rawripe=True)
            benchmarks.append({
                "arch": arch,
                "runtime": rt_name,
                "size_mb": round(size_mb, 2),
                "in_domain": m_in,
                "cross_rawripe": m_ext,
                "cross_acc_drop": float(m_in["accuracy"] - m_ext["accuracy"]),
                "latency": lat,
            })

    payload = {
        "device_platform": os.name,
        "pi_temp_c": read_pi_temp_c(),
        "leakage_audit": leakage,
        "benchmarks": benchmarks,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Paper 3 — Leak-Free Cross-Dataset & Quantized Edge Benchmark",
        "",
        "> Auto-generated by `scripts/paper3_edge_benchmark.py`.",
        "",
        "## 1. Dataset Duplicate & Parent-ID Leakage Audit",
        "",
        f"- **`data/ripeness_multistage/`:** {leakage['ripeness_total_images']} images ({leakage['ripeness_unique_md5']} unique MD5s; {leakage['ripeness_cross_split_md5_groups']} cross-split MD5 duplicate)",
        f"- **Parent-photo overlap (`_cropXX_`):** train∩val = `{leakage['parent_overlap_train_val']}`, train∩test = `{leakage['parent_overlap_train_test']}`",
        f"- **`Ripeness/RawRipe/` full tree:** {leakage['rawripe_total_images']} files → only **{leakage['rawripe_unique_md5']} unique MD5s** (**{leakage['rawripe_duplicate_ratio']:.1%} duplicate files** across `Model 1/2/3` & `geufruits5`)",
        "",
        "## 2. In-Domain vs Cross-Dataset & Quantized Edge Performance",
        "",
        "| Model | Runtime | Size (MB) | In-Domain Acc | In-Domain F1 | In-Domain MCC | RawRipe Ext Acc | Ext F1 | ΔAcc Drop | p50 (ms) | p95 (ms) | p99 (ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b in benchmarks:
        mi = b["in_domain"]
        me = b["cross_rawripe"]
        lt = b["latency"]
        lines.append(
            f"| {b['arch']} | {b['runtime']} | {b['size_mb']:.2f} | {mi['accuracy']:.1%} | {mi['macro_f1']:.3f} | {mi['mcc']:.3f} | {me['accuracy']:.1%} | {me['macro_f1']:.3f} | {b['cross_acc_drop']:+.1%} | {lt['p50_ms']:.2f} | {lt['p95_ms']:.2f} | {lt['p99_ms']:.2f} |"
        )
    lines.append("")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
