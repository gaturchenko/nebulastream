#!/usr/bin/env python3
"""Reference labels for the Bellevue pool, and the accuracy of stage 1 against them.

There is no ground truth for the Bellevue videos, so accuracy means agreement with a reference model: an expensive
detector run offline at full resolution, as in NoScope, Chameleon or VideoStorm. Its boxes count as ground truth.

`detect` runs one or more detectors (--model WEIGHTS:IMGSZ, default the reference YOLO26x at imgsz 1280, on the GPU)
on the original 1280x720 frames of the pool's video range, decoding each frame once for all of them, and stores every
detection above --conf in the original frame's pixel coordinates, so the labels stay valid when the stage-1 input size
changes; `evaluate` maps them into the pool's letterbox (frames.py) to compare them with stage 1. Other models than the reference are candidates for stage 1 (model size, input size).
  OUT_DIR/<weights stem>_<imgsz>.npz  position (frame index in the video) [n], counts [n], boxes [m, 4] x1 y1 x2 y2, conf [m], cls [m]
  (the detections of frame i are boxes[offsets[i]:offsets[i+1]], offsets = [0, cumsum(counts)])

`evaluate` matches stage 1's detections (pool/detections.npy, or a candidate's .npz) against the reference per frame and class group
(greedy by confidence, IoU >= --iou) and reports precision, recall and the fan-out error, i.e. how far the load stage 2
sees is from the reference's.

Usage:
  python reference_labels.py detect POOL_DIR OUT_DIR [--model yolo26x.pt:1280 --model yolo26n.pt:640 ...]
                                [--conf 0.05 --batch 16]
  python reference_labels.py engine POOL_DIR MODEL.onnx OUT.npz [--conf 0.05]
  python reference_labels.py evaluate POOL_DIR REF.npz [--candidate CAND.npz] [--stage1-conf 0.25 --ref-conf 0.25 --iou 0.5]
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # frames.py, also under python -I
from frames import probe

GROUPS = {"vehicle": [2, 3, 5, 7], "person": [0], "bicycle": [1]}


def full_frames(video: Path, start_s: float, count: int, sample_fps: float | None = None):
    info = probe(video)
    w, h = info["width"], info["height"]
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start_s}", "-i", str(video)]
    if sample_fps:
        cmd += ["-vf", f"fps={sample_fps}"]  # the same frames as frames.video_frames(sample_fps=...)
    cmd += ["-frames:v", str(count), "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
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
    models = []
    for spec in args.model or ["yolo26x.pt:1280"]:
        weights, imgsz = spec.rsplit(":", 1)
        models.append(dict(weights=weights, imgsz=int(imgsz), yolo=YOLO(weights), counts=[], boxes=[], conf=[], cls=[]))
    batch = []

    def flush() -> None:
        for m in models:
            # ultralytics reads numpy images as BGR, and returns boxes in the original frame's coordinates.
            for result in m["yolo"].predict([f[..., ::-1] for f in batch], imgsz=m["imgsz"], conf=args.conf,
                                            max_det=300, verbose=False, half=False):
                b = result.boxes
                m["counts"].append(len(b))
                m["boxes"].append(b.xyxy.cpu().numpy())
                m["conf"].append(b.conf.cpu().numpy())
                m["cls"].append(b.cls.cpu().numpy())
        batch.clear()

    video_fps = meta.get("video_fps", meta["fps"])
    first = round(source["start_s"] * video_fps)
    done = 0
    for frame in full_frames(video, source["start_s"], n, meta.get("sample_fps")):
        batch.append(frame)
        if len(batch) == args.batch:
            flush()
            done += args.batch
            if done % 1000 < args.batch:
                print(f"{done} frames", flush=True)
    if batch:
        done += len(batch)
        flush()
    if done != n:
        raise SystemExit(f"decoded {done} frames, the pool has {n}")
    args.output.mkdir(parents=True, exist_ok=True)
    for m in models:
        out = args.output / f"{Path(m['weights']).stem}_{m['imgsz']}.npz"
        np.savez_compressed(out, position=pool_positions(args.pool), counts=np.array(m["counts"]),
                            boxes=np.concatenate(m["boxes"]).astype(np.float32),
                            conf=np.concatenate(m["conf"]).astype(np.float32),
                            cls=np.concatenate(m["cls"]).astype(np.int16),
                            info=json.dumps(dict(weights=m["weights"], imgsz=m["imgsz"], conf=args.conf,
                                                 video=str(video), coordinates="frame",
                                                 frame_width=source["width"], frame_height=source["height"])))
        print(f"{out}: {n} frames, {sum(m['counts'])} detections above conf {args.conf}")


def pool_positions(pool: Path) -> np.ndarray:
    with open(pool / "frames.csv", newline="") as f:
        return np.array([int(row["position"]) for row in csv.DictReader(f)])


def from_pool(boxes: np.ndarray, meta: dict) -> np.ndarray:
    """The pool's letterbox -> original-frame pixel boxes (the inverse of to_pool)."""
    source = meta["sources"][0]
    scale = min(meta["width"] / source["width"], meta["height"] / source["height"])
    pad_x = (meta["width"] - round(source["width"] * scale)) // 2
    pad_y = (meta["height"] - round(source["height"] * scale)) // 2
    return (boxes - np.array([pad_x, pad_y, pad_x, pad_y], np.float32)) / np.float32(scale)


def engine(args) -> None:
    """A stage-1 model (e.g. the int8 variant) on the pool's frames in the engine's runtime, stored like detect's."""
    from engine_runtime import EngineModel
    from frames import to_model_input

    meta = json.loads((args.pool / "meta.json").read_text())
    frames = np.memmap(args.pool / "frames.u8", np.uint8, "r", shape=(meta["n"], 3, meta["height"], meta["width"]))
    model = EngineModel(args.model)
    counts, boxes, conf, cls = [], [], [], []
    for i in range(meta["n"]):
        d = model(to_model_input(frames[i])[None])[0]
        d = d[d[:, 4] > args.conf]
        counts.append(len(d))
        boxes.append(from_pool(d[:, :4], meta))
        conf.append(d[:, 4])
        cls.append(d[:, 5])
    source = meta["sources"][0]
    np.savez_compressed(args.output, position=pool_positions(args.pool), counts=np.array(counts),
                        boxes=np.concatenate(boxes).astype(np.float32), conf=np.concatenate(conf).astype(np.float32),
                        cls=np.concatenate(cls).astype(np.int16),
                        info=json.dumps(dict(weights=str(args.model), imgsz=f"{meta['width']}x{meta['height']}",
                                             conf=args.conf, runtime="engine", video=source["video"],
                                             coordinates="frame", frame_width=source["width"],
                                             frame_height=source["height"])))
    print(f"{args.output}: {meta['n']} frames, {sum(counts)} detections above conf {args.conf}")


def side(boxes: np.ndarray) -> np.ndarray:
    return np.sqrt(np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None))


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


def to_pool(boxes: np.ndarray, meta: dict) -> np.ndarray:
    """Original-frame pixel boxes -> the pool's letterbox (frames.letterbox_filter: scale to fit, centered padding)."""
    source = meta["sources"][0]
    scale = min(meta["width"] / source["width"], meta["height"] / source["height"])
    pad_x = (meta["width"] - round(source["width"] * scale)) // 2
    pad_y = (meta["height"] - round(source["height"] * scale)) // 2
    return boxes * scale + np.array([pad_x, pad_y, pad_x, pad_y], np.float32)


def load_detections(path: Path, meta: dict | None = None) -> dict:
    """A detect output, with its boxes mapped into the pool's letterbox if meta (the pool's meta.json) is given."""
    with np.load(path) as npz:  # an NpzFile decompresses an array on every access: load each once
        d = {key: npz[key] for key in npz.files}
    d["offsets"] = np.concatenate([[0], np.cumsum(d["counts"])])
    if meta is not None:
        d["boxes"] = to_pool(d["boxes"], meta)
    return d


def frame_rows(d: dict, i: int) -> np.ndarray:
    """Frame i of a detections .npz as rows x1, y1, x2, y2, conf, cls (the layout of pool/detections.npy)."""
    lo, hi = d["offsets"][i], d["offsets"][i + 1]
    return np.column_stack([d["boxes"][lo:hi], d["conf"][lo:hi], d["cls"][lo:hi]])


def evaluate(args) -> None:
    meta = json.loads((args.pool / "meta.json").read_text())
    ref = load_detections(args.reference, meta)
    info = json.loads(str(ref["info"]))
    if args.candidate:
        cand = load_detections(args.candidate, meta)
        stage1 = [frame_rows(cand, i) for i in range(len(cand["counts"]))]
        cinfo = json.loads(str(cand["info"]))
        name = f"{cinfo['weights']} at imgsz {cinfo['imgsz']}"
    else:
        stage1, name = np.load(args.pool / "detections.npy"), "stage 1 (pool)"
    offsets = ref["offsets"]
    print(f"reference {info['weights']} at imgsz {info['imgsz']} (conf > {args.ref_conf}) vs {name} "
          f"(conf > {args.stage1_conf}), IoU >= {args.iou}, {len(stage1)} frames"
          + (f", boxes with side >= {args.min_side} px" if args.min_side else ""))
    for group, classes in GROUPS.items():
        tp = n_pred = n_ref = 0
        fanout_pred, fanout_ref = [], []
        for i in range(len(stage1)):
            d = stage1[i]
            keep = (d[:, 4] > args.stage1_conf) & np.isin(d[:, 5], classes)
            lo, hi = offsets[i], offsets[i + 1]
            r = (ref["conf"][lo:hi] > args.ref_conf) & np.isin(ref["cls"][lo:hi], classes)
            pred, pred_conf, ref_boxes = d[keep, :4], d[keep, 4], ref["boxes"][lo:hi][r]
            if args.min_side:
                # Only objects big enough to matter (square root of the box area in the pool's letterbox), on both
                # sides, so a box near the bar is neither a miss nor a false positive because of the bar alone.
                big = side(pred) >= args.min_side
                pred, pred_conf, ref_boxes = pred[big], pred_conf[big], ref_boxes[side(ref_boxes) >= args.min_side]
            tp += match(pred, pred_conf, ref_boxes, args.iou)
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
    d.add_argument("output", type=Path, help="directory for one .npz per model")
    d.add_argument("--model", action="append", help="WEIGHTS:IMGSZ, repeatable (default yolo26x.pt:1280)")
    d.add_argument("--conf", type=float, default=0.05)
    d.add_argument("--batch", type=int, default=16)
    g = commands.add_parser("engine")
    g.add_argument("pool", type=Path)
    g.add_argument("model", type=Path, help="stage-1 ONNX model, e.g. DATA/model/yolo26n_640x384_top32_int8.onnx")
    g.add_argument("output", type=Path)
    g.add_argument("--conf", type=float, default=0.05)
    e = commands.add_parser("evaluate")
    e.add_argument("pool", type=Path)
    e.add_argument("reference", type=Path)
    e.add_argument("--candidate", type=Path, help="evaluate this detect output instead of the pool's stage 1")
    e.add_argument("--stage1-conf", type=float, default=0.25)
    e.add_argument("--ref-conf", type=float, default=0.25)
    e.add_argument("--iou", type=float, default=0.5)
    e.add_argument("--min-side", type=float, default=0, help="only boxes with sqrt(area) >= this, in pool pixels")
    args = parser.parse_args()
    {"detect": detect, "engine": engine, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
