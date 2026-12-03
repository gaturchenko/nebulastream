#!/usr/bin/env python3
"""Stage-2 accuracy per evaluation window: every stage-2 model variant (fp32, int8) against the SigLIP reference.

The crops and reference labels come from stage2_reference.py (`--name eval_<hhmm>`, the evaluation windows of
eval/run.sh); their boxes are fp32 stage 1's, so this isolates stage 2's own accuracy from stage 1's. Each model runs
in the engine's runtime (engine_runtime.py) at the given batch size, as int8 must be evaluated there, on --threads
threads (one thread, as in the engine, is too slow for tens of thousands of crops; more threads only change the
summation order). A window with more than --max-crops crops is scored on a fixed random sample of that many. Reported per
window: accuracy and balanced accuracy (mean per-class recall over the classes present), on all crops and on those
whose reference probability is >= --min-ref-prob, and the share of crops whose label differs from the fp32 model's.

Usage: python stage2_accuracy.py DATA [--windows 0008 0708 1208 1808 --models deit_tiny_vehicle5 ... --batch 4]
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # engine_runtime.py, also under python -I
from engine_runtime import EngineModel


def scores(pred: np.ndarray, label: np.ndarray) -> tuple[float, float]:
    recall = [float((pred[label == k] == k).mean()) for k in np.unique(label)]
    return float((pred == label).mean()), float(np.mean(recall))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("--windows", nargs="+", default=["0008", "0708", "1208", "1808"])
    parser.add_argument("--models", nargs="+", default=["deit_tiny_vehicle5", "deit_tiny_vehicle5_int8",
                                                        "deit_small_vehicle5", "deit_small_vehicle5_int8"])
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--min-ref-prob", type=float, default=0.6)
    parser.add_argument("--max-crops", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    engines = {m: EngineModel(args.data / f"model/{m}.onnx", batch=args.batch, threads=args.threads)
               for m in args.models}
    rows = []
    for window in args.windows:
        z = np.load(args.data / f"stage2/eval_{window}.npz")
        total = len(z["label"])
        all_crops = np.memmap(args.data / f"stage2/eval_{window}.u8", np.uint8, "r", shape=(total, 3, 224, 224))
        keep = np.arange(total) if total <= args.max_crops else np.sort(
            np.random.default_rng(0).choice(total, args.max_crops, replace=False))
        n = len(keep)
        crops = all_crops[keep]
        label, confident = z["label"][keep], z["probs"][keep].max(1) >= args.min_ref_prob
        classes = list(z["classes"])
        counts = ", ".join(f"{c} {k}" for c, k in zip(classes, np.bincount(label, minlength=len(classes))))
        print(f"{window}: {n} of {total} crops ({counts}); {confident.mean():.0%} with reference prob >= {args.min_ref_prob}",
              flush=True)
        preds = {}
        for m, engine in engines.items():
            preds[m] = np.concatenate([engine.run(crops[i:i + 256].astype(np.float32) / np.float32(255))[:, 0]
                                       for i in range(0, n, 256)]).astype(int)
        for m, pred in preds.items():
            acc, bal = scores(pred, label)
            acc_c, bal_c = scores(pred[confident], label[confident])
            base = m.removesuffix("_int8")
            flips = float((pred != preds[base]).mean()) if base in preds and base != m else 0.0
            rows.append(dict(window=window, model=m, crops=n, accuracy=acc, balanced=bal, accuracy_confident=acc_c,
                             balanced_confident=bal_c, differs_from_fp32=flips))
            print(f"  {m:26s} accuracy {acc:.3f} (confident {acc_c:.3f}), balanced {bal:.3f} (confident {bal_c:.3f})"
                  + (f", label differs from fp32 on {flips:.1%}" if base != m else ""), flush=True)
    out = args.data / "stage2/accuracy.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
