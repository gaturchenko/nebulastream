#!/usr/bin/env python3
"""Write a systest that checks the engine's stage 1 + UNNEST against the pool's onnxruntime detections.

The query runs the stage-1 model on a generated stream, unnests its top-K detections and keeps the rows that pass the
fan-out filter, so the engine emits exactly the generator's fan-out per frame. The expected rows are the pool's
detections of the frames the generator log lists, which onnxruntime computed on the same tensor bytes. With --model
(e.g. the int8 variant), the query uses that model and OpenVINO with the engine's settings (engine_runtime.py)
computes the expected rows with it on the pool's frames; onnxruntime's int8 differs from OpenVINO's.

Usage: python gen_stage1_test.py POOL_DIR LOG.csv OUT.test --frames STREAM.csv [--model model/X.onnx --data DIR]
                                 [--classes 2 3 5 7 --conf 0.25]
STREAM.csv (fanout_generator.py --csv) and the model must be in systest's --data directory.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # frames.py, also under python -I
from frames import STAGE1_MODEL, to_model_input

TEMPLATE = """\
# name: {name}
# description: Stage 1 of the video fan-out query: YOLO26n's top-{k} detections, unnested into one record per
#              detection and filtered to the fan-out classes {classes} at conf > {conf:g}. Expected rows are the pool's
#              onnxruntime detections of the generated frames ({log}), from {model}.
# groups: [Inference, Unnest, AdaptiveBaseline]

CREATE LOGICAL SOURCE camera(timestamp UINT64 NOT NULL, frameBase64 VARSIZED NOT NULL);
CREATE PHYSICAL SOURCE FOR camera TYPE File;
ATTACH FILE {frames}

CREATE MODEL detect ('{model}')
INPUT (frame VARSIZED)
OUTPUT (detections VARSIZED);

CREATE SINK objects(TIMESTAMP UINT64 NOT NULL, CLS FLOAT32 NOT NULL, CONF FLOAT32 NOT NULL, X1 FLOAT32 NOT NULL, Y1 FLOAT32 NOT NULL, X2 FLOAT32 NOT NULL, Y2 FLOAT32 NOT NULL) TYPE File;

SELECT timestamp, cls, conf, x1, y1, x2, y2
FROM UNNEST(detections, (x1 FLOAT32, y1 FLOAT32, x2 FLOAT32, y2 FLOAT32, conf FLOAT32, cls FLOAT32),
    MODEL_INFERENCE(detect, (SELECT timestamp, FROM_BASE64(frameBase64) AS frame FROM camera)))
WHERE conf > FLOAT32({conf:g}) AND ({class_predicate})
INTO objects;
----
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pool", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", required=True, help="stream CSV, relative to systest's --data directory")
    parser.add_argument("--classes", type=int, nargs="+", default=[2, 3, 5, 7])
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--model", help="stage-1 model relative to --data (default: the pool's detections)")
    parser.add_argument("--data", type=Path, default=Path.home() / "data/adaptive-baseline")
    args = parser.parse_args()

    detections = np.load(args.pool / "detections.npy", mmap_mode="r")
    k, model = detections.shape[1], STAGE1_MODEL
    if args.model:
        from engine_runtime import EngineModel

        meta = json.loads((args.pool / "meta.json").read_text())
        frames = np.memmap(args.pool / "frames.u8", np.uint8, "r", shape=(meta["n"], 3, meta["height"], meta["width"]))
        engine = EngineModel(args.data / args.model)
        with open(args.log, newline="") as f:
            ids = sorted({int(e["pool_id"]) for e in csv.DictReader(f)})
        own = {i: engine(to_model_input(frames[i])[None])[0] for i in ids}
        detections, model = own, args.model
    text = TEMPLATE.format(
        name=args.output.name,
        k=k,
        classes=args.classes,
        conf=args.conf,
        log=args.log.name,
        frames=args.frames,
        model=model,
        class_predicate=" OR ".join(f"cls = FLOAT32({c})" for c in args.classes),
    )
    rows = 0
    with open(args.log, newline="") as f:
        for entry in csv.DictReader(f):
            for x1, y1, x2, y2, conf, cls in detections[int(entry["pool_id"])]:
                if conf > np.float32(args.conf) and int(cls) in args.classes:
                    text += f"{entry['timestamp_ms']},{cls:.6f},{conf:.6f},{x1:.6f},{y1:.6f},{x2:.6f},{y2:.6f}\n"
                    rows += 1
    args.output.write_text(text)
    print(f"{args.output}: {rows} expected rows")


if __name__ == "__main__":
    main()
