#!/usr/bin/env python3
"""Turn a Waymo camera CSV (timestamp, base64 JPEG) into the video cascade query's frame source.

Each output line is `timestamp,frame`, where frame is the base64 of the model input tensor's raw
bytes: f32, RGB, CHW, scaled to [0, 1], downscaled from 1920x1280 to --width x --height with
INTER_AREA. The query decodes it with FROM_BASE64 and hands the bytes to both models unchanged,
so the engine does no image work. One 480x320 frame is 1.8 MB of tensor, 2.5 MB of base64.

Usage: python prepare_frames.py IN.csv OUT.csv [--width 480 --height 320 --start 0 --limit N]
"""

import argparse
import base64
import csv
import sys

import cv2
import numpy as np


def frame_tensor(jpeg_base64: str, width: int, height: int) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(base64.b64decode(jpeg_base64), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("cannot decode frame")
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32) / np.float32(255.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--start", type=int, default=0, help="first frame (0-based) to keep")
    parser.add_argument("--limit", type=int, default=None, help="number of frames to keep")
    args = parser.parse_args()

    csv.field_size_limit(sys.maxsize)
    written = 0
    with open(args.input, newline="") as fin, open(args.output, "w") as fout:
        for index, row in enumerate(csv.reader(fin)):
            if index < args.start:
                continue
            if args.limit is not None and written >= args.limit:
                break
            tensor = frame_tensor(row[1], args.width, args.height)
            fout.write(f"{int(row[0])},{base64.b64encode(tensor.tobytes()).decode('ascii')}\n")
            written += 1
    print(f"wrote {written} frames ({args.width}x{args.height}) to {args.output}")


if __name__ == "__main__":
    main()
