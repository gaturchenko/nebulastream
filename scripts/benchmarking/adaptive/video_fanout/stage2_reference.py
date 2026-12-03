#!/usr/bin/env python3
"""Reference labels and training crops for stage 2 (vehicle type), from a range of a video.

For every sampled frame (--fps, default 1), stage 1 (frames.STAGE1_MODEL in onnxruntime, on the letterboxed frame as
the query sees it) finds the vehicles (COCO car, motorcycle, bus, truck at conf > 0.25). Each vehicle gets
  - a reference label: a vision-language model (default SigLIP so400m) classifies the box cut from the original
    full-resolution frame (with a 10% margin) zero-shot among PROMPTS, whose probabilities are summed into the task's
    CLASSES (car and SUV are one class: from above the reference cannot tell them apart; a motorcycle prompt only
    attracted dark cars, and stage 1 found no motorcycles in the first 5 minutes). It is the stage-2 counterpart of the stage-1
    reference detector: no ground truth exists, so accuracy means agreement with it;
  - a training crop: the box cut from the letterboxed stage-1 frame exactly as CROP_RESIZE does (roi_align,
    aligned, sampling_ratio 1) at 224x224, stored as uint8. These are the crops DeiT sees in the query.

Outputs in OUT_DIR, NAME from --name:
  NAME.npz     position [n] (frame index in the video), box [n, 4] (stage-1 letterbox coordinates), det_conf [n],
               det_cls [n], label [n] (index into classes), probs [n, C] (per class), prompt_probs [n, P], classes,
               prompts, info (JSON)
  NAME.u8      uint8 [n, 3, 224, 224] training crops (numpy.memmap)

Usage: python stage2_reference.py VIDEO OUT_DIR --name train --start 300 --duration 1800 [--fps 1]
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # frames.py, also under python -I
from frames import STAGE1_HEIGHT, STAGE1_MODEL, STAGE1_WIDTH, letterbox_filter, probe

PROMPTS = ["car", "SUV", "pickup truck", "van", "bus", "truck"]
CLASSES = ["passenger car", "pickup truck", "van", "bus", "truck"]
PROMPT_CLASS = [0, 0, 1, 2, 3, 4]  # the class of each prompt
PROMPT = "a photo of a {}, seen from above by a traffic camera"
VEHICLES = [2, 3, 5, 7]
SIZE = 224


def sampled_frames(video: Path, start_s: float, duration_s: float, fps: float):
    """(frame index, full-resolution RGB [H, W, 3], letterboxed RGB [h, w, 3]) for frames sampled at fps.

    Two ffmpeg processes with the same fps filter in front decode the same frames, one kept at full resolution, one
    letterboxed like frames.video_frames."""
    info = probe(video)
    W, H = info["width"], info["height"]
    base = ["ffmpeg", "-v", "error", "-ss", f"{start_s}", "-i", str(video), "-t", f"{duration_s}"]
    sample = f"fps={fps}"
    full = subprocess.Popen(base + ["-vf", sample, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    small = subprocess.Popen(base + ["-vf", f"{sample},{letterbox_filter(W, H, STAGE1_WIDTH, STAGE1_HEIGHT)}",
                                     "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    i = 0
    while True:
        a = full.stdout.read(W * H * 3)
        b = small.stdout.read(STAGE1_WIDTH * STAGE1_HEIGHT * 3)
        if len(a) < W * H * 3 or len(b) < STAGE1_WIDTH * STAGE1_HEIGHT * 3:
            break
        position = round(start_s * info["fps"] + i * info["fps"] / fps)
        yield position, np.frombuffer(a, np.uint8).reshape(H, W, 3), np.frombuffer(b, np.uint8).reshape(
            STAGE1_HEIGHT, STAGE1_WIDTH, 3)
        i += 1
    full.wait()
    small.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--data", type=Path, default=Path.home() / "data/adaptive-baseline",
                        help="directory holding frames.STAGE1_MODEL")
    parser.add_argument("--labeler", default="google/siglip-so400m-patch14-384")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--margin", type=float, default=0.1)
    args = parser.parse_args()

    import onnxruntime as ort
    import torch
    from torchvision.ops import roi_align
    from transformers import AutoModel, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector = ort.InferenceSession(str(args.data / STAGE1_MODEL), providers=["CPUExecutionProvider"])
    processor = AutoProcessor.from_pretrained(args.labeler)
    labeler = AutoModel.from_pretrained(args.labeler, torch_dtype=torch.float16).to(device).eval()
    with torch.no_grad():
        text = processor(text=[PROMPT.format(c) for c in PROMPTS], padding="max_length", return_tensors="pt").to(device)
        text_features = labeler.get_text_features(**text)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    info = probe(args.video)
    scale = min(STAGE1_WIDTH / info["width"], STAGE1_HEIGHT / info["height"])
    pad = np.array([(STAGE1_WIDTH - round(info["width"] * scale)) // 2,
                    (STAGE1_HEIGHT - round(info["height"] * scale)) // 2] * 2, np.float32)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = dict(position=[], box=[], det_conf=[], det_cls=[], label=[], probs=[], prompt_probs=[])
    to_class = np.zeros((len(PROMPTS), len(CLASSES)), np.float32)
    to_class[np.arange(len(PROMPTS)), PROMPT_CLASS] = 1
    frames_seen = 0
    with open(args.out_dir / f"{args.name}.u8", "wb") as crops_out:
        for position, full, small in sampled_frames(args.video, args.start, args.duration, args.fps):
            frames_seen += 1
            x = (small.transpose(2, 0, 1).astype(np.float32) / np.float32(255.0))[None]
            det = detector.run(None, {"images": x})[0][0]
            det = det[(det[:, 4] > args.conf) & np.isin(det[:, 5], VEHICLES)]
            if len(det) == 0:
                continue
            boxes = det[:, :4]
            # Training crops: CROP_RESIZE's sampling on the letterboxed frame.
            rois = torch.cat([torch.zeros(len(boxes), 1), torch.from_numpy(boxes)], 1)
            crops = roi_align(torch.from_numpy(x), rois, (SIZE, SIZE), 1.0, sampling_ratio=1, aligned=True)
            crops_out.write(np.clip(np.rint(crops.numpy() * 255), 0, 255).astype(np.uint8).tobytes())
            # Reference: the same boxes in the full-resolution frame, with a margin.
            full_boxes = (boxes - pad) / scale
            images = []
            for x1, y1, x2, y2 in full_boxes:
                mw, mh = (x2 - x1) * args.margin, (y2 - y1) * args.margin
                x1, y1 = int(max(0, np.floor(x1 - mw))), int(max(0, np.floor(y1 - mh)))
                x2, y2 = int(min(full.shape[1], np.ceil(x2 + mw))), int(min(full.shape[0], np.ceil(y2 + mh)))
                images.append(full[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)])
            with torch.no_grad():
                pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device, torch.float16)
                image_features = labeler.get_image_features(pixel_values=pixels)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                logits = (image_features @ text_features.T).float() * labeler.logit_scale.exp().float()
                prompt_probs = logits.softmax(-1).cpu().numpy()
                probs = prompt_probs @ to_class
            rows["position"] += [position] * len(det)
            rows["box"].append(boxes)
            rows["det_conf"].append(det[:, 4])
            rows["det_cls"].append(det[:, 5])
            rows["label"].append(probs.argmax(1))
            rows["probs"].append(probs)
            rows["prompt_probs"].append(prompt_probs)
            if frames_seen % 100 == 0:
                print(f"{frames_seen} frames, {len(rows['position'])} vehicles", flush=True)

    n = len(rows["position"])
    np.savez_compressed(args.out_dir / f"{args.name}.npz", position=np.array(rows["position"]),
                        box=np.concatenate(rows["box"]).astype(np.float32),
                        det_conf=np.concatenate(rows["det_conf"]).astype(np.float32),
                        det_cls=np.concatenate(rows["det_cls"]).astype(np.int16),
                        label=np.concatenate(rows["label"]).astype(np.int16),
                        probs=np.concatenate(rows["probs"]).astype(np.float32),
                        prompt_probs=np.concatenate(rows["prompt_probs"]).astype(np.float32),
                        classes=np.array(CLASSES), prompts=np.array(PROMPTS),
                        info=json.dumps(dict(video=str(args.video), start_s=args.start, duration_s=args.duration,
                                             fps=args.fps, labeler=args.labeler, prompt=PROMPT, conf=args.conf,
                                             margin=args.margin, stage1=STAGE1_MODEL, frames=frames_seen)))
    counts = np.bincount(np.concatenate(rows["label"]), minlength=len(CLASSES))
    print(f"{args.name}: {frames_seen} frames, {n} vehicles; reference labels "
          + ", ".join(f"{c} {k}" for c, k in zip(CLASSES, counts)))


if __name__ == "__main__":
    main()
