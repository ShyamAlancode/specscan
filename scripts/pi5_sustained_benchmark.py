#!/usr/bin/env python3
"""Paper 3 — Raspberry Pi 5 Sustained Latency, RAM & Thermal Benchmark.

Run on Raspberry Pi 5 (ARM64) once hardware is connected. Supports ONNX Runtime
(FP32 / INT8) and optional TFLite (`ai_edge_litert` or `tflite_runtime`), logging
per-minute p50/p95/p99 latency, RSS memory (MB), CPU clock (MHz), and SoC
temperature (°C) across active vs passive cooling runs.

Usage:
  python scripts/pi5_sustained_benchmark.py --model models/edge/resnet18_int8.onnx --minutes 5 --cooling passive
  python scripts/pi5_sustained_benchmark.py --model models/edge/mobilenet_v3_fp32.onnx --minutes 5 --cooling active
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

try:
    import psutil
except ImportError:
    psutil = None


def read_cpu_temp_c() -> float | None:
    p = Path("/sys/class/thermal/thermal_zone0/temp")
    return float(p.read_text().strip()) / 1000.0 if p.exists() else None


def read_cpu_freq_mhz() -> float | None:
    p = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    return float(p.read_text().strip()) / 1000.0 if p.exists() else None


def read_rss_mb() -> float | None:
    if psutil is not None:
        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    return None


def make_runner(model_path: Path, threads: int):
    ext = model_path.suffix.lower()
    x = np.random.randn(1, 3, 224, 224).astype(np.float32)

    if ext == ".onnx":
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0].name
        return lambda: sess.run(None, {inp: x})

    if ext == ".tflite":
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            from tflite_runtime.interpreter import Interpreter
        interp = Interpreter(model_path=str(model_path), num_threads=threads)
        interp.allocate_tensors()
        in_idx = interp.get_input_details()[0]["index"]
        x_nhwc = np.transpose(x, (0, 2, 3, 1))
        def _run():
            interp.set_tensor(in_idx, x_nhwc)
            interp.invoke()
        return _run

    raise ValueError(f"Unsupported model extension: {ext} (expected .onnx or .tflite)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pi 5 Sustained Thermal & Tail-Latency Benchmark")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=5.0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cooling", choices=["active", "passive", "unknown"], default="unknown")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/tables"))
    args = parser.parse_args()

    run_once = make_runner(args.model, args.threads)
    for _ in range(20):
        run_once()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"pi5_{args.model.stem}_{args.cooling}"
    csv_path = args.out_dir / f"{stem}_timeseries.csv"
    json_path = args.out_dir / f"{stem}_summary.json"

    total_sec = args.minutes * 60.0
    t_start = time.monotonic()
    bucket_start = t_start
    bucket_lat = []
    buckets = []

    while True:
        now = time.monotonic()
        if now - t_start >= total_sec:
            break
        t0 = time.perf_counter()
        run_once()
        bucket_lat.append((time.perf_counter() - t0) * 1000.0)

        if now - bucket_start >= 60.0 or (now - t_start) >= total_sec:
            minute_idx = len(buckets) + 1
            buckets.append({
                "minute": minute_idx,
                "n_inferences": len(bucket_lat),
                "p50_ms": round(float(np.percentile(bucket_lat, 50)), 3),
                "p95_ms": round(float(np.percentile(bucket_lat, 95)), 3),
                "p99_ms": round(float(np.percentile(bucket_lat, 99)), 3),
                "cpu_temp_c": read_cpu_temp_c(),
                "cpu_freq_mhz": read_cpu_freq_mhz(),
                "rss_mb": read_rss_mb(),
            })
            print(buckets[-1])
            bucket_lat = []
            bucket_start = now

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        if buckets:
            w = csv.DictWriter(f, fieldnames=list(buckets[0].keys()))
            w.writeheader()
            w.writerows(buckets)

    summary = {
        "model": str(args.model),
        "cooling": args.cooling,
        "threads": args.threads,
        "minutes": args.minutes,
        "buckets": buckets,
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved: {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
