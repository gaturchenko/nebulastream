#!/usr/bin/env python3
"""Build the count-indexed frame pool for the fan-out generator from traffic videos.

Every frame of the given video range is letterboxed once (frames.video_frames) and run through the stage-1 model with
onnxruntime. The pool keeps the frame and the model's full output, so the generator can compute a frame's fan-out
(detections passing the query's class and confidence filter) for any filter without rerunning the model, and can
replay the video in its original order (the real fan-out trace). Stage 1 in the engine gives the same fan-out as
onnxruntime on every frame (compare_stage1.py), so a frame's indexed count is the fan-out the query sees.

Pool directory layout:
  frames.u8       uint8 [n, 3, H, W], raw, row-major (open with numpy.memmap)
  detections.npy  f32   [n, K, 6]: x1, y1, x2, y2, conf, cls, descending conf
  frames.csv      id, source, camera, segment, timestamp_us, position (frame index within the video)
  meta.json       H, W, K, n, fps, model path + sha256, sources

A pool frame takes 737 KB at 640x384: five minutes of 30 FPS video are 9,000 frames, 6.6 GB.

Usage: python build_pool.py OUT_DIR --model model/yolo26n_640x384_top32.onnx --video V.mp4 [--camera NAME] [--start 0 --duration 300]
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))  # frames.py, also under python -I
from frames import STAGE1_HEIGHT, STAGE1_WIDTH, probe, to_model_input, video_frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--camera", help="camera name in frames.csv (default: the video's file name)")
    parser.add_argument("--start", type=float, default=0.0, help="first second of the video")
    parser.add_argument("--duration", type=float, default=300.0, help="seconds of video")
    parser.add_argument("--sample-fps", type=float, help="keep this many frames per second of video (default: all)")
    parser.add_argument("--width", type=int, default=STAGE1_WIDTH)
    parser.add_argument("--height", type=int, default=STAGE1_HEIGHT)
    parser.add_argument("--threads", type=int, default=8, help="onnxruntime intra-op threads")
    parser.add_argument("--batch", type=int, default=8, help="frames per onnxruntime call")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(str(args.model), options, providers=["CPUExecutionProvider"])
    info = probe(args.video)
    camera = args.camera or args.video.stem

    detections, rows, pending = [], [], []

    def flush(frames_out) -> None:
        output = session.run(None, {"images": np.stack([to_model_input(f) for _, f in pending])})[0]
        for (index, frame), out in zip(pending, output):
            frames_out.write(frame.tobytes())
            detections.append(out)
            rows.append(dict(id=len(rows), source=args.video.name, camera=camera, segment=camera,
                             timestamp_us=round(index * 1e6 / info["fps"]), position=index))
        pending.clear()

    with open(args.out_dir / "frames.u8", "wb") as frames_out:
        for index, frame in video_frames(args.video, args.width, args.height, args.start, args.duration,
                                         sample_fps=args.sample_fps):
            pending.append((index, frame))
            if len(pending) == args.batch:
                flush(frames_out)
                if len(rows) % 1000 < args.batch:
                    print(f"{len(rows)} frames", flush=True)
        if pending:
            flush(frames_out)

    detections = np.stack(detections).astype(np.float32)
    k = detections.shape[1]
    np.save(args.out_dir / "detections.npy", detections)
    with open(args.out_dir / "frames.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # fps is the pool's frame rate (what a recorded replay strides over), video_fps the video's.
    fps = args.sample_fps or info["fps"]
    meta = dict(height=args.height, width=args.width, k=k, n=len(rows), fps=fps, video_fps=info["fps"],
                sample_fps=args.sample_fps, model=str(args.model),
                model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                sources=[dict(video=str(args.video), camera=camera, start_s=args.start, duration_s=args.duration,
                              width=info["width"], height=info["height"])])
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"pool: {len(rows)} frames of {camera} at {fps:.2f} FPS, K={k}, in {args.out_dir}")


if __name__ == "__main__":
    main()
