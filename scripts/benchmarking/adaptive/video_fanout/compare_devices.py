#!/usr/bin/env python3
"""Stage-1 vehicle accuracy against the YOLO26x reference on two devices, the x86 laptop and the Raspberry Pi (ARM).

For each evaluation window (eval/<hhmm>/, see the README's step 3a) and stage-1 model (fp32, int8, int8 with mixed
calibration): recall and precision on each device, for all boxes and for sides >= 16 px, and how much the two devices'
outputs agree (frames whose vehicle count differs, x86 boxes the Pi also finds at IoU >= 0.5). The x86 detections are
the pool's stage 1 (fp32) and the step-3a int8 files; the Pi ones come from pi/run_eval.sh (pi_<model>.npz, copied
next to them). Writes EVAL/pi_vs_x86.csv.

  python compare_devices.py ~/data/adaptive-baseline/eval
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference_labels import GROUPS, frame_rows, load_detections, match, side

EVAL = Path(sys.argv[1]).expanduser()
CONF, REF_CONF, IOU = 0.25, 0.25, 0.5
VEH = GROUPS["vehicle"]
MODELS = {  # name: (x86 file, Pi file); x86 fp32 = the pool's own stage 1
    "fp32": (None, "pi_yolo26n_640x384_top32.npz"),
    "int8": ("yolo26n_640_int8.npz", "pi_yolo26n_640x384_top32_int8.npz"),
    "int8_mixed": ("yolo26n_640_int8_mixed.npz", "pi_yolo26n_640x384_top32_int8_mixed.npz"),
}


def frames_of(window: Path, name: str | None, meta: dict) -> list[np.ndarray]:
    if name is None:
        return list(np.load(window / "pool/detections.npy"))
    d = load_detections(window / name, meta)
    return [frame_rows(d, i) for i in range(len(d["counts"]))]


def vehicles(rows: np.ndarray, min_side: float) -> np.ndarray:
    v = rows[(rows[:, 4] > CONF) & np.isin(rows[:, 5], VEH)]
    return v[side(v[:, :4]) >= min_side] if min_side else v


def accuracy(stage1, ref, min_side):
    tp = n_pred = n_ref = 0
    for i, d in enumerate(stage1):
        lo, hi = ref["offsets"][i], ref["offsets"][i + 1]
        r = (ref["conf"][lo:hi] > REF_CONF) & np.isin(ref["cls"][lo:hi], VEH)
        rb = ref["boxes"][lo:hi][r]
        if min_side:
            rb = rb[side(rb) >= min_side]
        p = vehicles(d, min_side)
        tp += match(p[:, :4], p[:, 4], rb, IOU)
        n_pred, n_ref = n_pred + len(p), n_ref + len(rb)
    return tp / n_pred, tp / n_ref, n_pred


rows = []
for window in sorted(p for p in EVAL.iterdir() if p.is_dir()):
    meta = json.loads((window / "pool/meta.json").read_text())
    ref = load_detections(window / "reference/yolo26x_1280.npz", meta)
    for model, (x86_name, pi_name) in MODELS.items():
        if not (window / pi_name).exists():
            continue
        x86, pi = frames_of(window, x86_name, meta), frames_of(window, pi_name, meta)
        assert len(x86) == len(pi)
        row = dict(window=window.name, model=model)
        for min_side in (0, 16):
            for host, stage1 in (("x86", x86), ("pi", pi)):
                prec, rec, n = accuracy(stage1, ref, min_side)
                row[f"{host}_recall_{min_side}"], row[f"{host}_precision_{min_side}"] = rec, prec
                row[f"{host}_vehicles_{min_side}"] = n
        # Agreement of the fan-out (all sizes): frames whose vehicle count differs, and x86 boxes the Pi also finds.
        cx = np.array([len(vehicles(d, 0)) for d in x86])
        cp = np.array([len(vehicles(d, 0)) for d in pi])
        same = sum(match(vehicles(p, 0)[:, :4], vehicles(p, 0)[:, 4], vehicles(x, 0)[:, :4], IOU) for x, p in zip(x86, pi))
        row.update(frames_count_differs=float((cx != cp).mean()), mean_abs_count_diff=float(np.abs(cx - cp).mean()),
                   x86_boxes_found_on_pi=same / max(cx.sum(), 1))
        rows.append(row)
        print(f"{window.name} {model:10s} recall>=16 x86 {row['x86_recall_16']:.3f} pi {row['pi_recall_16']:.3f} | "
              f"precision>=16 x86 {row['x86_precision_16']:.3f} pi {row['pi_precision_16']:.3f} | "
              f"recall all x86 {row['x86_recall_0']:.3f} pi {row['pi_recall_0']:.3f} | "
              f"count differs {row['frames_count_differs']:.1%}, |diff| {row['mean_abs_count_diff']:.2f}, "
              f"x86 boxes on pi {row['x86_boxes_found_on_pi']:.1%}", flush=True)

out = EVAL / "pi_vs_x86.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("written", out)
