#!/usr/bin/env python3
"""Reference labels for the Bellevue pool, and the accuracy of stage 1 against them.

There is no ground truth for the Bellevue videos, so accuracy means agreement with a reference model: an expensive
detector run offline at full resolution, as in NoScope, Chameleon or VideoStorm. Its boxes count as ground truth.

`detect` runs the reference detector (default YOLO26x at imgsz 1280, on the GPU) on the original 1280x720 frames of
the pool's video range, and stores every detection above --conf in the pool's coordinates (the 480x320 letterbox of
frames.py), so they compare directly with stage 1:
  OUT.npz  position (frame index in the video) [n], counts [n], boxes [m, 4] x1 y1 x2 y2, conf [m], cls [m]
  (the detections of frame i are boxes[offsets[i]:offsets[i+1]], offsets = [0, cumsum(counts)])

`evaluate` matches stage 1's detections (pool/detections.npy) against the reference per frame and class group
(greedy by confidence, IoU >= --iou) and reports precision, recall and the fan-out error, i.e. how far the load stage 2
sees is from the reference's.

Usage:
  python reference_labels.py detect POOL_DIR OUT.npz [--weights yolo26x.pt --imgsz 1280 --conf 0.05 --batch 16]
  python reference_labels.py evaluate POOL_DIR REF.npz [--stage1-conf 0.25 --ref-conf 0.25 --iou 0.5]
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # frames.py, also under python -I
from frames import probe

GROUPS = {"vehicle": [2, 3, 5, 7], "person": [0], "bicycle": [1]}


def full_frames(video: Path, start_s: float, count: int):
    info = probe(video)
    w, h = info["width"], info["height"]
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start_s}", "-i", str(video), "-frames:v", str(count),
           "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as ffmpeg:
        while True:
            data = ffmpeg.stdout.read(w * h * 3)
            if len(data) < w * h * 3:
                break
            yield np.frombuffer(data, np.uint8).reshape(h, w, 3)


def detect(args) -> None:
    from ultralytics import YOLO

    meta = json.loads((args.pool / "meta.json").read_text())
    source = meta["sources"][0]
    video, n = Path(source["video"]), meta["n"]
    # The pool's letterbox: scale to fit, centered padding (frames.letterbox_filter).
    scale = min(meta["width"] / source["width"], meta["height"] / source["height"])
    pad_x = (meta["width"] - round(source["width"] * scale)) // 2
    pad_y = (meta["height"] - round(source["height"] * scale)) // 2
    offset = np.array([pad_x, pad_y, pad_x, pad_y], np.float32)

    model = YOLO(args.weights)
    counts, boxes, confs, classes, batch = [], [], [], [], []

    def flush() -> None:
        # ultralytics reads numpy images as BGR.
        for result in model.predict([f[..., ::-1] for f in batch], imgsz=args.imgsz, conf=args.conf, max_det=300,
                                    verbose=False, half=False):
            b = result.boxes
            counts.append(len(b))
            boxes.append(b.xyxy.cpu().numpy() * scale + offset)
            confs.append(b.conf.cpu().numpy())
            classes.append(b.cls.cpu().numpy())
        batch.clear()

    first = round(source["start_s"] * meta["fps"])
    for frame in full_frames(video, source["start_s"], n):
        batch.append(frame)
        if len(batch) == args.batch:
            flush()
            if len(counts) % 1000 < args.batch:
                print(f"{len(counts)} frames", flush=True)
    if batch:
        flush()
    if len(counts) != n:
        raise SystemExit(f"decoded {len(counts)} frames, the pool has {n}")
    np.savez_compressed(args.output, position=np.arange(first, first + n), counts=np.array(counts),
                        boxes=np.concatenate(boxes).astype(np.float32), conf=np.concatenate(confs).astype(np.float32),
                        cls=np.concatenate(classes).astype(np.int16),
                        info=json.dumps(dict(weights=args.weights, imgsz=args.imgsz, conf=args.conf, video=str(video))))
    print(f"{args.output}: {n} frames, {sum(counts)} detections above conf {args.conf}")


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(pred: np.ndarray, pred_conf: np.ndarray, ref: np.ndarray, threshold: float) -> int:
    """Greedy one-to-one matching in order of prediction confidence; returns the number of matched predictions."""
    if len(pred) == 0 or len(ref) == 0:
        return 0
    overlaps = iou(pred[np.argsort(-pred_conf)], ref)
    used, matched = np.zeros(len(ref), bool), 0
    for row in overlaps:
        row = np.where(used, -1.0, row)
        j = int(row.argmax())
        if row[j] >= threshold:
            used[j], matched = True, matched + 1
    return matched


def evaluate(args) -> None:
    stage1 = np.load(args.pool / "detections.npy")
    with np.load(args.reference) as npz:  # an NpzFile decompresses an array on every access: load each once
        ref = {key: npz[key] for key in npz.files}
    offsets = np.concatenate([[0], np.cumsum(ref["counts"])])
    info = json.loads(str(ref["info"]))
    print(f"reference {info['weights']} at imgsz {info['imgsz']} (conf > {args.ref_conf}) vs stage 1 "
          f"(conf > {args.stage1_conf}), IoU >= {args.iou}, {len(stage1)} frames")
    for group, classes in GROUPS.items():
        tp = n_pred = n_ref = 0
        fanout_pred, fanout_ref = [], []
        for i in range(len(stage1)):
            d = stage1[i]
            keep = (d[:, 4] > args.stage1_conf) & np.isin(d[:, 5], classes)
            lo, hi = offsets[i], offsets[i + 1]
            r = (ref["conf"][lo:hi] > args.ref_conf) & np.isin(ref["cls"][lo:hi], classes)
            pred, ref_boxes = d[keep, :4], ref["boxes"][lo:hi][r]
            tp += match(pred, d[keep, 4], ref_boxes, args.iou)
            n_pred, n_ref = n_pred + len(pred), n_ref + len(ref_boxes)
            fanout_pred.append(len(pred))
            fanout_ref.append(len(ref_boxes))
        fp, fr = np.array(fanout_pred), np.array(fanout_ref)
        precision = tp / n_pred if n_pred else float("nan")
        recall = tp / n_ref if n_ref else float("nan")
        print(f"  {group:8s} stage 1 {n_pred:6d}, reference {n_ref:6d}, matched {tp:6d}: precision {precision:.3f}, "
              f"recall {recall:.3f}; fan-out per frame stage 1 {fp.mean():.2f} vs reference {fr.mean():.2f}, "
              f"mean |error| {np.abs(fp - fr).mean():.2f}, frames with reference > 0: {(fr > 0).mean():.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    d = commands.add_parser("detect")
    d.add_argument("pool", type=Path)
    d.add_argument("output", type=Path)
    d.add_argument("--weights", default="yolo26x.pt")
    d.add_argument("--imgsz", type=int, default=1280)
    d.add_argument("--conf", type=float, default=0.05)
    d.add_argument("--batch", type=int, default=16)
    e = commands.add_parser("evaluate")
    e.add_argument("pool", type=Path)
    e.add_argument("reference", type=Path)
    e.add_argument("--stage1-conf", type=float, default=0.25)
    e.add_argument("--ref-conf", type=float, default=0.25)
    e.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()
    {"detect": detect, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
