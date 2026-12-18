#!/usr/bin/env python3
"""Paper 3 — Fruit-Grouped Apple Defect Audit (Healthy vs Bruise/Rot/Scab) & Stem/Calyx FP Check.

Usage (once public defect RGB dataset is placed in data/quality/apple_defect/):
  python scripts/paper3_defect_audit.py --data-dir data/quality/apple_defect
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, matthews_corrcoef
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models, transforms

VAL_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def infer_fruit_group(path: Path) -> str:
    """Group augmented/multi-angle filenames by base stem before `_aug`/`_rot`/`_crop`."""
    stem = path.stem
    stem = re.sub(r"(_aug\d+|_rot\d+|_flip|_crop\d+|_\d+)$", "", stem, flags=re.I)
    return f"{path.parent.name}:{stem}"


def load_deduped_dataset(data_dir: Path):
    classes = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    if len(classes) < 2:
        raise ValueError(f"Expected >=2 class subdirectories in {data_dir}, found: {classes}")

    seen_md5 = set()
    xs, ys, groups, paths = [], [], [], []
    dup_count = 0
    for idx, cls in enumerate(classes):
        for p in sorted((data_dir / cls).rglob("*")):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            h = hashlib.md5(p.read_bytes()).hexdigest()
            if h in seen_md5:
                dup_count += 1
                continue
            seen_md5.add(h)
            with Image.open(p) as im:
                xs.append(VAL_TF(im.convert("RGB")).numpy())
            ys.append(idx)
            groups.append(infer_fruit_group(p))
            paths.append(str(p))

    return (
        np.stack(xs, axis=0).astype(np.float32),
        np.array(ys, dtype=np.int64),
        np.array(groups),
        paths,
        classes,
        dup_count,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 3 Defect Audit (Fruit-Grouped)")
    parser.add_argument("--data-dir", type=Path, default=Path("data/quality/apple_defect"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--out-json", type=Path, default=Path("reports/tables/paper3_defect_audit.json"))
    args = parser.parse_args()

    if not args.data_dir.exists():
        raise SystemExit(
            f"Dataset folder not found: {args.data_dir}\n"
            "Place a public apple defect dataset (e.g. Healthy/, Bruise/, Rot/, Scab/) there first."
        )

    X, y, groups, paths, classes, dups = load_deduped_dataset(args.data_dir)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_idx, te_idx = next(splitter.split(X, y, groups))
    assert len(set(groups[tr_idx]) & set(groups[te_idx])) == 0

    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    crit = nn.CrossEntropyLoss()

    loader = DataLoader(TensorDataset(torch.from_numpy(X[tr_idx]), torch.from_numpy(y[tr_idx])), batch_size=32, shuffle=True)
    model.train()
    for _ in range(args.epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(X[te_idx])).argmax(dim=1).numpy()

    report = classification_report(y[te_idx], preds, target_names=classes, output_dict=True)
    cm = confusion_matrix(y[te_idx], preds).tolist()
    mcc = float(matthews_corrcoef(y[te_idx], preds))

    # Log false positives on Healthy class for manual stem/calyx inspection
    healthy_idx = next((i for i, c in enumerate(classes) if c.lower() in {"healthy", "good", "fresh", "normal"}), 0)
    false_positives = [
        {"path": paths[te_idx[k]], "pred": classes[preds[k]]}
        for k in range(len(te_idx))
        if y[te_idx[k]] == healthy_idx and preds[k] != healthy_idx
    ]

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "classes": classes,
        "exact_duplicates_removed": dups,
        "n_train": int(len(tr_idx)),
        "n_test": int(len(te_idx)),
        "mcc": mcc,
        "confusion_matrix": cm,
        "classification_report": report,
        "healthy_false_positives_for_stem_calyx_review": false_positives[:50],
    }
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved defect audit -> {args.out_json} | MCC={mcc:.3f} | Healthy FPs={len(false_positives)}")


if __name__ == "__main__":
    main()
