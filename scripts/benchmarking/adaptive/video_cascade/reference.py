#!/usr/bin/env python3
"""Evaluate the video cascade outside NES with onnxruntime, for checking query results and for the
stage-2 rate trace.

Writes one line per frame: timestamp, stage-1 person count, whether the frame passes the cascade
filter (persons >= --min-persons), and, for frames that pass, the stage-2 person and vehicle counts.
With --summary-window-ms it also prints the frames per window that reach stage 2, i.e. the input
rate of the second inference operator.

Usage: python reference.py FRAMES.csv STAGE1.onnx STAGE2.onnx OUT.csv [--min-persons 1]
"""

import argparse
import base64
import csv
import sys
from collections import Counter

import numpy as np
import onnxruntime as ort


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("frames")
    parser.add_argument("stage1")
    parser.add_argument("stage2")
    parser.add_argument("output")
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--min-persons", type=float, default=1.0)
    parser.add_argument("--summary-window-ms", type=int, default=1000)
    args = parser.parse_args()

    csv.field_size_limit(sys.maxsize)
    stage1 = ort.InferenceSession(args.stage1, providers=["CPUExecutionProvider"])
    stage2 = ort.InferenceSession(args.stage2, providers=["CPUExecutionProvider"])
    per_window = Counter()
    frames = passed = 0
    with open(args.frames, newline="") as fin, open(args.output, "w") as fout:
        fout.write("timestamp,stage1_persons,passed,persons,vehicles\n")
        for row in csv.reader(fin):
            ts = int(row[0])
            images = np.frombuffer(base64.b64decode(row[1]), np.float32).reshape(1, 3, args.height, args.width)
            s1 = float(stage1.run(None, {"images": images})[0][0, 0])
            window = ts // args.summary_window_ms
            per_window[window] += 0
            frames += 1
            if s1 >= args.min_persons:
                persons, vehicles = stage2.run(None, {"images": images})[0][0]
                fout.write(f"{ts},{s1:g},1,{persons:g},{vehicles:g}\n")
                per_window[window] += 1
                passed += 1
            else:
                fout.write(f"{ts},{s1:g},0,,\n")
    print(f"{frames} frames, {passed} reach stage 2 ({passed / max(frames, 1):.0%})")
    rates = [per_window[w] for w in sorted(per_window)]
    print(f"stage-2 frames per {args.summary_window_ms} ms window: {rates}")


if __name__ == "__main__":
    main()
