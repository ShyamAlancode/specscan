#!/usr/bin/env python3
"""Paper 3 — INT8 Calibration Ablation (MinMax vs Entropy vs Percentile) + ShuffleNetV2.

Tests whether Entropy or Percentile (99.99%) calibration rescues HardSwish/SiLU
architectures (MobileNetV3-Small, EfficientNet-B0) under static QDQ INT8,
and trains + quantizes ShuffleNetV2_x1_0 (pure ReLU + channel shuffle).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import (
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.preprocess import quant_pre_process
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper3_edge_benchmark as p3  # noqa: E402

OUT_JSON = p3.REPO_ROOT / "reports" / "tables" / "paper3_quant_ablation.json"
OUT_MD = p3.REPO_ROOT / "reports" / "tables" / "paper3_quant_ablation.md"


def train_shufflenet_v2(x_calib_check: np.ndarray, epochs: int = 4) -> Path:
    """Train ShuffleNetV2_x1_0 on ripeness_multistage/train and save checkpoint."""
    ckpt_path = p3.MODELS_DIR / "ripeness_shufflenet_v2.pth"
    if ckpt_path.exists():
        return ckpt_path

    x_tr, y_tr = p3.load_images_tensor(p3.DATA_DIR / "train", p3.CLASS_NAMES)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
        batch_size=32,
        shuffle=True,
    )

    net = models.shufflenet_v2_x1_0(weights=models.ShuffleNet_V2_X1_0_Weights.DEFAULT)
    net.fc = nn.Linear(net.fc.in_features, 3)

    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    net.train()
    for ep in range(1, epochs + 1):
        loss_sum = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = crit(net(xb), yb)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * len(xb)
        print(f"  ShuffleNetV2 epoch {ep}/{epochs}: loss={loss_sum / len(x_tr):.4f}")

    torch.save({"arch": "shufflenet_v2_x1_0", "model_state_dict": net.state_dict()}, ckpt_path)
    return ckpt_path


def main() -> None:
    p3.EDGE_DIR.mkdir(parents=True, exist_ok=True)
    x_test, y_test = p3.load_images_tensor(p3.DATA_DIR / "test", p3.CLASS_NAMES)
    x_ext, y_ext = p3.load_images_tensor(p3.DATA_DIR / "external_rawripe", ["immature", "mature"])

    calib_imgs = []
    for cls in p3.CLASS_NAMES:
        for img_p in sorted((p3.DATA_DIR / "train" / cls).iterdir())[:20]:
            if img_p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                with Image.open(img_p) as im:
                    calib_imgs.append(p3.VAL_TRANSFORM(im.convert("RGB")).numpy())
    x_calib = np.stack(calib_imgs, axis=0).astype(np.float32)

    # Train & export ShuffleNetV2 if not already present
    shuf_ckpt = train_shufflenet_v2(x_calib)
    shuf_net = models.shufflenet_v2_x1_0(weights=None)
    shuf_net.fc = nn.Linear(shuf_net.fc.in_features, 3)
    shuf_state = torch.load(shuf_ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
    shuf_net.load_state_dict(shuf_state)
    shuf_net.eval()
    shuf_fp32 = p3.EDGE_DIR / "shufflenet_v2_fp32.onnx"
    torch.onnx.export(
        shuf_net, torch.randn(1, 3, 224, 224), str(shuf_fp32),
        input_names=["input"], output_names=["logits"], opset_version=17, dynamo=False,
    )

    methods = [
        ("MinMax", CalibrationMethod.MinMax, {}),
        ("Entropy", CalibrationMethod.Entropy, {}),
        ("Percentile_99.99", CalibrationMethod.Percentile, {"percentile": 99.99}),
    ]

    rows = []
    for arch in ["mobilenet_v3", "efficientnet_b0", "resnet18", "shufflenet_v2"]:
        fp32_path = p3.EDGE_DIR / f"{arch}_fp32.onnx"
        prep_path = p3.EDGE_DIR / f"{arch}_ablation_prep.onnx"
        quant_pre_process(str(fp32_path), str(prep_path))

        # FP32 baseline
        sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
        m_in_fp32 = p3.eval_predictions(p3.predict_onnx(sess_fp32, x_test), y_test, False)
        m_ext_fp32 = p3.eval_predictions(p3.predict_onnx(sess_fp32, x_ext), y_ext, True)
        rows.append({
            "arch": arch, "method": "FP32",
            "in_acc": m_in_fp32["accuracy"], "in_f1": m_in_fp32["macro_f1"],
            "ext_acc": m_ext_fp32["accuracy"], "ext_f1": m_ext_fp32["macro_f1"],
        })

        for m_name, cal_method, extra in methods:
            out_int8 = p3.EDGE_DIR / f"{arch}_int8_{m_name}.onnx"
            quantize_static(
                str(prep_path),
                str(out_int8),
                calibration_data_reader=p3.ImageCalibReader("input", x_calib),
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                calibrate_method=cal_method,
                extra_options=extra if extra else None,
            )
            sess_q = ort.InferenceSession(str(out_int8), providers=["CPUExecutionProvider"])
            m_in = p3.eval_predictions(p3.predict_onnx(sess_q, x_test), y_test, False)
            m_ext = p3.eval_predictions(p3.predict_onnx(sess_q, x_ext), y_ext, True)
            rows.append({
                "arch": arch, "method": f"INT8_{m_name}",
                "in_acc": m_in["accuracy"], "in_f1": m_in["macro_f1"],
                "ext_acc": m_ext["accuracy"], "ext_f1": m_ext["macro_f1"],
            })
        prep_path.unlink(missing_ok=True)

    OUT_JSON.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    lines = [
        "# Paper 3 — INT8 Calibration Ablation & ShuffleNetV2",
        "",
        "| Arch | Precision / Calibration | In-Domain Acc | In-Domain F1 | RawRipe Ext Acc | Ext F1 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['arch']} | {r['method']} | {r['in_acc']:.1%} | {r['in_f1']:.3f} | {r['ext_acc']:.1%} | {r['ext_f1']:.3f} |"
        )
    lines.append("")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
