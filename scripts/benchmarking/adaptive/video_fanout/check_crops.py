#!/usr/bin/env python3
"""Check the engine's CROP_RESIZE on real frames against torchvision's roi_align.

`write` emits a systest that runs stage 1 + UNNEST + the fan-out filter on a generated stream and crops every
remaining detection out of its frame with CROP_RESIZE. The test has no expected rows (systest reports it as failed);
its sink output is what `compare` reads. `compare` recomputes each crop with
torchvision.ops.roi_align(aligned=True, sampling_ratio=1), which samples at the same half-pixel positions, on the
frame tensor from the stream CSV and the box the engine printed. The boxes come from the engine itself, so the check
isolates CROP_RESIZE from OpenVINO/onnxruntime noise in stage 1.

Usage:
  python check_crops.py write OUT.test --frames STREAM.csv [--size 224 --classes 2 3 5 7 --conf 0.25]
  python check_crops.py compare STREAM.csv SINK_OUTPUT.csv [--size 224 --atol 1e-4]
STREAM.csv (fanout_generator.py --csv) and model/yolo26n_640x384_top32.onnx must be in systest's --data directory.
"""

import argparse
import base64
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # frames.py, also under python -I
from frames import STAGE1_HEIGHT, STAGE1_WIDTH

HEIGHT, WIDTH = STAGE1_HEIGHT, STAGE1_WIDTH

TEMPLATE = """\
# name: {name}
# description: CROP_RESIZE of every fan-out detection of stage 1 to {size}x{size}. No expected rows: compare the sink
#              output with check_crops.py compare.
# groups: [Inference, Unnest, AdaptiveBaseline]

CREATE LOGICAL SOURCE camera(timestamp UINT64 NOT NULL, frameBase64 VARSIZED NOT NULL);
CREATE PHYSICAL SOURCE FOR camera TYPE File;
ATTACH FILE {frames}

CREATE MODEL detect ('model/yolo26n_640x384_top32.onnx')
INPUT (frame VARSIZED)
OUTPUT (detections VARSIZED);

CREATE SINK crops(TIMESTAMP UINT64 NOT NULL, X1 FLOAT32 NOT NULL, Y1 FLOAT32 NOT NULL, X2 FLOAT32 NOT NULL, Y2 FLOAT32 NOT NULL, CROP VARSIZED NOT NULL) TYPE File;

SELECT timestamp, x1, y1, x2, y2,
       TO_BASE64(CROP_RESIZE(frame, UINT32(3), UINT32({height}), UINT32({width}), x1, y1, x2, y2, UINT32({size}), UINT32({size}))) AS crop
FROM UNNEST(detections, (x1 FLOAT32, y1 FLOAT32, x2 FLOAT32, y2 FLOAT32, conf FLOAT32, cls FLOAT32),
    MODEL_INFERENCE(detect, (SELECT timestamp, FROM_BASE64(frameBase64) AS frame FROM camera)))
WHERE conf > FLOAT32({conf:g}) AND ({class_predicate})
INTO crops;
----
"""


def write(args) -> None:
    args.output.write_text(
        TEMPLATE.format(
            name=args.output.name,
            size=args.size,
            frames=args.frames,
            height=HEIGHT,
            width=WIDTH,
            conf=args.conf,
            class_predicate=" OR ".join(f"cls = FLOAT32({c})" for c in args.classes),
        )
    )
    print(f"wrote {args.output}")


def compare(args) -> None:
    import torch
    from torchvision.ops import roi_align

    csv.field_size_limit(sys.maxsize)
    frames = {}
    with open(args.stream, newline="") as f:
        for timestamp, field in csv.reader(f):
            frames[int(timestamp)] = np.frombuffer(base64.b64decode(field), np.float32).reshape(3, HEIGHT, WIDTH)

    worst, rows, outside = 0.0, 0, 0
    with open(args.actual, newline="") as f:
        for row in csv.reader(f):
            if not row or not row[0].isdigit():
                continue
            timestamp, box, crop = int(row[0]), [float(v) for v in row[1:5]], row[5]
            actual = np.frombuffer(base64.b64decode(crop), np.float32).reshape(3, args.size, args.size)
            x1, y1, x2, y2 = box
            # roi_align zeroes samples more than one pixel outside the image, CROP_RESIZE repeats the edge; YOLO clips
            # its boxes to the image, so this does not occur, but it would be a false mismatch.
            if x1 < -0.5 or y1 < -0.5 or x2 > WIDTH + 0.5 or y2 > HEIGHT + 0.5:
                outside += 1
                continue
            expected = roi_align(
                torch.from_numpy(frames[timestamp].copy())[None],
                torch.tensor([[0.0, *box]], dtype=torch.float32),
                output_size=(args.size, args.size),
                spatial_scale=1.0,
                sampling_ratio=1,
                aligned=True,
            )[0].numpy()
            worst = max(worst, float(np.abs(actual - expected).max()))
            rows += 1
    print(f"{rows} crops compared ({outside} skipped as outside the image), max abs difference {worst:.3g}")
    if rows == 0 or worst > args.atol:
        sys.exit(1)
    print("ok")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    w = commands.add_parser("write")
    w.add_argument("output", type=Path)
    w.add_argument("--frames", required=True, help="stream CSV, relative to systest's --data directory")
    w.add_argument("--size", type=int, default=224)
    w.add_argument("--classes", type=int, nargs="+", default=[2, 3, 5, 7])
    w.add_argument("--conf", type=float, default=0.25)
    c = commands.add_parser("compare")
    c.add_argument("stream", type=Path)
    c.add_argument("actual", type=Path)
    c.add_argument("--size", type=int, default=224)
    c.add_argument("--atol", type=float, default=1e-4)
    args = parser.parse_args()
    if args.command == "write":
        write(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
