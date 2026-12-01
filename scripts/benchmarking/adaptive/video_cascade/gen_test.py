#!/usr/bin/env python3
"""Write the video cascade query as a systest file.

The query is the first baseline of the adaptive inference optimizer: a two-stage cascade over a
fixed-rate camera stream in which the second inference operator sees a varying input rate.

  camera (10 FPS) -> FROM_BASE64 -> YOLO26n person count (every frame)
                  -> WHERE candidates >= MIN_PERSONS
                  -> YOLO26s person + vehicle count (only flagged frames) -> sink

The source rate is fixed; the rate at the second MODEL_INFERENCE follows the share of frames that
show a person, 0..10 frames/s on Waymo camera_1 (see reference.py).

With --reference (reference.py's output for the same frames), the test lists the expected rows, so
systest checks the engine against onnxruntime. Without it, the test has no expected rows, which is
what a benchmark run wants. Paths in the test are relative to systest's --data directory, which
must hold FRAMES and model/{yolo26n_persons,yolo26s_counts}.onnx.

With --source tcp, the camera is a TCP source that connects to replay_frames.py, which must be
listening before systest starts and paces the frames (10 FPS by default, Waymo's camera rate).
Only then does the second operator's rate follow the scene in time; the file source reads as fast
as the pipeline allows.

Usage: python gen_test.py OUT.test --frames camera_1_480x320.csv [--reference camera_1_reference.csv]
                          [--source tcp --tcp-port 9100] [--config KEY=VALUES ...]
"""

import argparse
import csv
from pathlib import Path

TEMPLATE = """\
# name: {name}
# description: Two-stage video cascade over {frames} ({source_note}): YOLO26n counts the persons in every frame, and only frames
#              with at least {min_persons:g} go on to YOLO26s, which counts persons and vehicles. The second
#              inference operator's input rate follows the scene. {expected_note}
# groups: [Inference, AdaptiveBaseline]
{config}
CREATE LOGICAL SOURCE camera(timestamp UINT64 NOT NULL, frameBase64 VARSIZED NOT NULL);
{physical_source}

CREATE MODEL detectPersons ('model/yolo26n_persons.onnx')
INPUT (frame VARSIZED)
OUTPUT (candidates FLOAT32);

CREATE MODEL countObjects ('model/yolo26s_counts.onnx')
INPUT (frame VARSIZED)
OUTPUT (persons FLOAT32, vehicles FLOAT32);

CREATE SINK cascadeResult(TIMESTAMP UINT64 NOT NULL, CANDIDATES FLOAT32 NOT NULL, PERSONS FLOAT32 NOT NULL, VEHICLES FLOAT32 NOT NULL) TYPE File;

SELECT timestamp, candidates, persons, vehicles
FROM MODEL_INFERENCE(countObjects, (
    SELECT timestamp, frame, candidates
    FROM MODEL_INFERENCE(detectPersons, (SELECT timestamp, FROM_BASE64(frameBase64) AS frame FROM camera))
    WHERE candidates >= FLOAT32({min_persons:g})
))
INTO cascadeResult;
----
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", required=True, help="frame CSV, relative to systest's --data directory")
    parser.add_argument("--reference", type=Path, help="reference.py output for the same frames")
    parser.add_argument("--min-persons", type=float, default=1.0)
    parser.add_argument(
        "--source",
        choices=["file", "tcp"],
        default="file",
        help="file: read FRAMES as fast as possible; tcp: connect to replay_frames.py, which paces FRAMES at a frame rate",
    )
    parser.add_argument("--tcp-host", default="localhost")
    parser.add_argument("--tcp-port", type=int, default=9100)
    parser.add_argument(
        "--config",
        action="append",
        default=[],
        metavar="KEY=VALUES",
        help="GlobalConfiguration line, e.g. worker.query_engine.number_of_worker_threads=[1,4]",
    )
    args = parser.parse_args()

    config = "".join(f"GlobalConfiguration {key}: {value}\n" for key, value in (c.split("=", 1) for c in args.config))
    if args.source == "file":
        physical_source = f"CREATE PHYSICAL SOURCE FOR camera TYPE File;\nATTACH FILE {args.frames}"
        source_note = "file source, as fast as possible"
    else:
        physical_source = (
            "CREATE PHYSICAL SOURCE FOR camera TYPE TCP SET(\n"
            f"    '{args.tcp_host}' AS \"SOURCE\".SOCKET_HOST,\n"
            f"    {args.tcp_port} AS \"SOURCE\".SOCKET_PORT,\n"
            "    10 AS \"SOURCE\".FLUSH_INTERVAL_MS,\n"
            "    60000 AS \"SOURCE\".CONNECT_TIMEOUT_MS,\n"
            "    'CSV' AS INPUT_FORMATTER.\"TYPE\"\n"
            ");"
        )
        source_note = "TCP source fed by replay_frames.py"
    text = TEMPLATE.format(
        physical_source=physical_source,
        source_note=source_note,
        name=args.output.name,
        frames=args.frames,
        min_persons=args.min_persons,
        expected_note="Expected rows from reference.py (onnxruntime)." if args.reference else "No expected rows (benchmark).",
        config=("\n" + config) if config else "",
    )
    if args.reference:
        with open(args.reference, newline="") as f:
            for row in csv.DictReader(f):
                if row["passed"] == "1":
                    values = (float(row["stage1_persons"]), float(row["persons"]), float(row["vehicles"]))
                    text += f"{row['timestamp']}," + ",".join(f"{v:.6f}" for v in values) + "\n"
    args.output.write_text(text)


if __name__ == "__main__":
    main()
