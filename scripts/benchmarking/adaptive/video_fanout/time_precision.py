#!/usr/bin/env python3
"""Single-core inference time of the query's models in fp32 and int8, per batch size (precision knob, step 2).

Every (model, precision, batch size) is compiled as the engine compiles it (engine_runtime.EngineModel: ovc-equivalent
conversion, OpenVINO 2025.3, ACCURACY, LATENCY, one thread) and timed on random input, whose values do not change the
cost. A configuration is timed for at least --min-calls calls and --min-seconds seconds after --warmup calls, and the
median call time is kept. The rounds are interleaved (every configuration once per round), so slow drift of the machine
spreads over all configurations instead of biasing some; the result is the median over rounds.

Output: OUT_DIR/timing.csv (one row per round and configuration) and a table of the time per item (per frame for
stage 1, per crop for stage 2) with the int8 speedup.

Usage: python time_precision.py DATA OUT_DIR [--batches 1 2 4 8 16 --rounds 3]
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from engine_runtime import EngineModel
from frames import STAGE1_HEIGHT, STAGE1_MODEL, STAGE1_WIDTH

MODELS = {
    "yolo26n": (STAGE1_MODEL, (3, STAGE1_HEIGHT, STAGE1_WIDTH)),
    "deit_tiny": ("model/deit_tiny_vehicle5.onnx", (3, 224, 224)),
    "deit_small": ("model/deit_small_vehicle5.onnx", (3, 224, 224)),
}


def int8_path(path: str) -> str:
    return path.removesuffix(".onnx") + "_int8.onnx"


def time_calls(model: EngineModel, x: np.ndarray, warmup: int, min_calls: int, min_seconds: float) -> np.ndarray:
    for _ in range(warmup):
        model(x)
    times, start = [], time.perf_counter()
    while len(times) < min_calls or time.perf_counter() - start < min_seconds:
        t = time.perf_counter()
        model(x)
        times.append(time.perf_counter() - t)
    return np.array(times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--min-calls", type=int, default=20)
    parser.add_argument("--min-seconds", type=float, default=2.0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    configs = [(m, p, b) for m in args.models for p in ("fp32", "int8") for b in args.batches]
    compiled = {}
    for m, p, b in configs:
        path, _ = MODELS[m]
        compiled[(m, p, b)] = EngineModel(args.data / (path if p == "fp32" else int8_path(path)), batch=b)
    print(f"compiled {len(configs)} configurations", flush=True)

    rows = []
    with open(args.out_dir / "timing.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, ["round", "model", "precision", "batch", "calls", "median_call_ms", "p10_call_ms",
                                    "p90_call_ms", "median_item_ms"])
        writer.writeheader()
        for r in range(args.rounds):
            for m, p, b in configs:
                x = rng.random((b, *MODELS[m][1]), dtype=np.float32)
                t = time_calls(compiled[(m, p, b)], x, args.warmup, args.min_calls, args.min_seconds) * 1000
                row = dict(round=r + 1, model=m, precision=p, batch=b, calls=len(t),
                           median_call_ms=round(float(np.median(t)), 3), p10_call_ms=round(float(np.quantile(t, .1)), 3),
                           p90_call_ms=round(float(np.quantile(t, .9)), 3),
                           median_item_ms=round(float(np.median(t)) / b, 3))
                writer.writerow(row)
                f.flush()
                rows.append(row)
            print(f"round {r + 1} done", flush=True)

    print(f"\n{'model':>10} {'b':>3} {'fp32 ms/item':>13} {'int8 ms/item':>13} {'speedup':>8}  (median over rounds; "
          "round spread fp32 / int8)")
    for m in args.models:
        for b in args.batches:
            item = {p: [r["median_item_ms"] for r in rows if r["model"] == m and r["precision"] == p and r["batch"] == b]
                    for p in ("fp32", "int8")}
            f32, i8 = np.median(item["fp32"]), np.median(item["int8"])
            spread = lambda v: (max(v) - min(v)) / np.median(v)
            print(f"{m:>10} {b:>3} {f32:13.2f} {i8:13.2f} {f32 / i8:7.2f}x  ({spread(item['fp32']):.0%} / "
                  f"{spread(item['int8']):.0%})")


if __name__ == "__main__":
    main()
