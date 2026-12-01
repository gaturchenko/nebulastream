#!/usr/bin/env python3
"""Check the full two-stage fan-out query against onnxruntime, and its results across inference batch sizes.

`write` emits the query: stage 1 (YOLO26n) on a generated stream, UNNEST of its detections, the fan-out filter,
CROP_RESIZE of each remaining box and stage 2 (DeiT top-1) on the crops. The test has no expected rows (systest reports
it as failed); its sink output is what `compare` reads.

`compare` recomputes stage 2 for every output row: the crop with torchvision's roi_align (the sampling CROP_RESIZE
implements, checked by check_crops.py) on the frame from the stream CSV and the box the engine printed, then the stage-2
ONNX model in onnxruntime. Taking the boxes from the engine isolates stage 2 from the ~1e-4 px OpenVINO/onnxruntime
noise in stage 1. With several sink outputs (e.g. runs at different --batch-classify), it also checks that they
hold the same rows.

Usage:
  python check_stage2.py write OUT.test --frames STREAM.csv [--model model/deit_tiny_top1.onnx --classes 2 3 5 7 --conf 0.25
                                                           --batch-detect 1 --batch-classify 8]
  python check_stage2.py compare STREAM.csv MODEL.onnx SINK_OUTPUT.csv [MORE_SINK_OUTPUTS.csv ...] [--atol 1e-3]
STREAM.csv (fanout_generator.py --csv) and the models must be in systest's --data directory.
"""

import argparse
import base64
import csv
import sys
from pathlib import Path

import numpy as np

HEIGHT, WIDTH, SIZE = 320, 480, 224

TEMPLATE = """\
# name: {name}
# description: The two-stage video fan-out query: YOLO26n detections, unnested and filtered to the fan-out classes
#              {classes} at conf > {conf:g}, cropped to {size}x{size} and classified by {model}.
#              No expected rows: compare the sink output with check_stage2.py compare.
# groups: [Inference, Unnest, AdaptiveBaseline]

CREATE LOGICAL SOURCE camera(timestamp UINT64 NOT NULL, frameBase64 VARSIZED NOT NULL);
CREATE PHYSICAL SOURCE FOR camera TYPE File;
ATTACH FILE {frames}

CREATE MODEL detect ('model/yolo26n_top32.onnx')
INPUT (frame VARSIZED)
OUTPUT (detections VARSIZED){detect_options};

CREATE MODEL classify ('{model}')
INPUT (crop VARSIZED)
OUTPUT (label FLOAT32, prob FLOAT32){classify_options};

CREATE SINK objects(TIMESTAMP UINT64 NOT NULL, X1 FLOAT32 NOT NULL, Y1 FLOAT32 NOT NULL, X2 FLOAT32 NOT NULL, Y2 FLOAT32 NOT NULL, LABEL FLOAT32 NOT NULL, PROB FLOAT32 NOT NULL) TYPE File;

SELECT timestamp, x1, y1, x2, y2, label, prob
FROM MODEL_INFERENCE(classify,
    (SELECT timestamp, x1, y1, x2, y2,
            CROP_RESIZE(frame, UINT32(3), UINT32({height}), UINT32({width}), x1, y1, x2, y2, UINT32({size}), UINT32({size})) AS crop
     FROM UNNEST(detections, (x1 FLOAT32, y1 FLOAT32, x2 FLOAT32, y2 FLOAT32, conf FLOAT32, cls FLOAT32),
         MODEL_INFERENCE(detect, (SELECT timestamp, FROM_BASE64(frameBase64) AS frame FROM camera)))
     WHERE conf > FLOAT32({conf:g}) AND ({class_predicate})))
INTO objects;
----
"""


def write(args) -> None:
    args.output.write_text(
        TEMPLATE.format(
            name=args.output.name,
            classes=args.classes,
            conf=args.conf,
            size=SIZE,
            model=args.model,
            frames=args.frames,
            height=HEIGHT,
            width=WIDTH,
            class_predicate=" OR ".join(f"cls = FLOAT32({c})" for c in args.classes),
            detect_options=batch_option(args.batch_detect),
            classify_options=batch_option(args.batch_classify),
        )
    )
    print(f"wrote {args.output}")


def batch_option(batch_size: int | None) -> str:
    # Without a declared batch size the model runs unbatched.
    return "" if batch_size is None else f"\nSET ({batch_size} AS INFERENCE.BATCH_SIZE)"


def read_rows(path: Path) -> list[tuple[int, tuple[float, ...], int, float]]:
    rows = []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if row and row[0].isdigit():
                rows.append((int(row[0]), tuple(float(v) for v in row[1:5]), int(float(row[5])), float(row[6])))
    return sorted(rows)


def compare(args) -> None:
    import onnxruntime as ort
    import torch
    from torchvision.ops import roi_align

    runs = [read_rows(path) for path in args.actual]
    for path, rows in zip(args.actual[1:], runs[1:]):
        same = len(rows) == len(runs[0]) and all(
            a[0] == b[0] and np.allclose(a[1], b[1], atol=1e-3) and a[2] == b[2] and abs(a[3] - b[3]) <= args.atol
            for a, b in zip(rows, runs[0])
        )
        print(f"{path.parent.name}: {len(rows)} rows, {'same as' if same else 'DIFFERENT from'} {args.actual[0].parent.name}")
        if not same:
            sys.exit(1)

    csv.field_size_limit(sys.maxsize)
    frames = {}
    with open(args.stream, newline="") as f:
        for timestamp, field in csv.reader(f):
            frames[int(timestamp)] = torch.from_numpy(
                np.frombuffer(base64.b64decode(field), np.float32).reshape(3, HEIGHT, WIDTH).copy()
            )
    rows = runs[0]
    crops = torch.cat(
        [
            roi_align(frames[t][None], torch.tensor([[0.0, *box]]), (SIZE, SIZE), 1.0, sampling_ratio=1, aligned=True)
            for t, box, _, _ in rows
        ]
    ).numpy()
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    expected = np.concatenate([session.run(None, {"crops": crops[i : i + 16]})[0] for i in range(0, len(crops), 16)])

    labels = np.array([r[2] for r in rows])
    probs = np.array([r[3] for r in rows])
    mismatched = np.flatnonzero(labels != expected[:, 0].astype(int))
    prob_diff = np.abs(probs - expected[:, 1])
    print(
        f"{len(rows)} rows from {len({r[0] for r in rows})} frames: {len(mismatched)} labels differ from onnxruntime, "
        f"max probability difference {prob_diff.max():.2g}"
    )
    for i in mismatched[:10]:
        print(f"  t={rows[i][0]} box={rows[i][1]}: engine {labels[i]} ({probs[i]:.3f}), onnxruntime "
              f"{int(expected[i, 0])} ({expected[i, 1]:.3f})")
    # A label may only flip where the top two classes are within the numeric noise of each other.
    if len(rows) == 0 or prob_diff[labels == expected[:, 0].astype(int)].max(initial=0) > args.atol or len(mismatched) > 0:
        sys.exit(1)
    print("ok")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    w = commands.add_parser("write")
    w.add_argument("output", type=Path)
    w.add_argument("--frames", required=True, help="stream CSV, relative to systest's --data directory")
    w.add_argument("--model", default="model/deit_tiny_top1.onnx", help="relative to systest's --data directory")
    w.add_argument("--classes", type=int, nargs="+", default=[2, 3, 5, 7])
    w.add_argument("--conf", type=float, default=0.25)
    w.add_argument("--batch-detect", type=int, help="INFERENCE.BATCH_SIZE of stage 1 (default: unbatched)")
    w.add_argument("--batch-classify", type=int, help="INFERENCE.BATCH_SIZE of stage 2 (default: unbatched)")
    c = commands.add_parser("compare")
    c.add_argument("stream", type=Path)
    c.add_argument("model", type=Path)
    c.add_argument("actual", type=Path, nargs="+")
    c.add_argument("--atol", type=float, default=1e-3)
    args = parser.parse_args()
    if args.command == "write":
        write(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
