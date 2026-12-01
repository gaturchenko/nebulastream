#!/usr/bin/env python3
"""Build the count-indexed frame pool for the fan-out generator.

Every frame of the given Waymo sources is preprocessed once (frames.decode_frame) and run through
the stage-1 model with onnxruntime. The pool keeps the frame and the model's full output, so the
generator can compute a frame's fan-out (detections passing the query's class and confidence
filter) for any filter without rerunning the model. Stage 1 in the engine gives the same fan-out as
onnxruntime on every frame (compare_stage1.py), so a frame's indexed count is the fan-out the query sees.

Pool directory layout:
  frames.u8       uint8 [n, 3, H, W], raw, row-major (open with numpy.memmap)
  detections.npy  f32   [n, K, 6]: x1, y1, x2, y2, conf, cls, descending conf
  frames.csv      id, source, camera, segment, timestamp_us, position (frame order within source+camera)
  meta.json       H, W, K, n, model path + sha256, sources

Frames that are byte-identical after preprocessing to one already in the pool are skipped (the
camera_*.csv files are exports of the same five validation segments as the parquet files).

Sources: Waymo camera CSVs (timestamp_ms, base64 JPEG; a gap > 1 s starts a new segment) and
Waymo v2 camera_image parquet files (segment and camera from the key columns).

Usage: python build_pool.py OUT_DIR --model yolo26n_top32.onnx [--csv camera_*.csv] [--parquet DIR/*.parquet]
"""

import argparse
import base64
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))  # frames.py, also under python -I
from frames import decode_frame, to_model_input


def csv_frames(path: Path):
    csv.field_size_limit(sys.maxsize)
    camera = path.stem
    segment, last_ms = 0, None
    with open(path, newline="") as f:
        for position, row in enumerate(csv.reader(f)):
            ts_ms = int(row[0])
            if last_ms is not None and abs(ts_ms - last_ms) > 1000:
                segment += 1
            last_ms = ts_ms
            yield dict(source=path.name, camera=camera, segment=f"{camera}/{segment}", timestamp_us=ts_ms * 1000,
                       position=position), base64.b64decode(row[1])


def parquet_frames(path: Path):
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["key.segment_context_name", "key.frame_timestamp_micros", "key.camera_name",
                                         "[CameraImageComponent].image"])
    rows = sorted(zip(*(table.column(i).to_pylist() for i in range(4))), key=lambda r: (r[2], r[1]))
    positions = {}
    for segment, ts, camera, image in rows:
        position = positions.get(camera, 0)
        positions[camera] = position + 1
        yield dict(source=path.name, camera=f"waymo_camera_{camera}", segment=segment, timestamp_us=ts,
                   position=position), image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--csv", type=Path, nargs="*", default=[])
    parser.add_argument("--parquet", type=Path, nargs="*", default=[])
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--threads", type=int, default=4, help="onnxruntime intra-op threads")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(str(args.model), options, providers=["CPUExecutionProvider"])

    detections, rows, seen, duplicates = [], [], set(), 0
    with open(args.out_dir / "frames.u8", "wb") as frames_out:
        sources = [csv_frames(p) for p in args.csv] + [parquet_frames(p) for p in args.parquet]
        for source in sources:
            for info, jpeg in source:
                frame = decode_frame(jpeg, args.width, args.height)
                digest = hashlib.sha256(frame.tobytes()).digest()
                if digest in seen:  # e.g. the camera CSVs are exports of the validation parquet files
                    duplicates += 1
                    continue
                seen.add(digest)
                output = session.run(None, {"images": to_model_input(frame)[None]})[0][0]
                frames_out.write(frame.tobytes())
                detections.append(output)
                rows.append(dict(id=len(rows), **info))
                if len(rows) % 500 == 0:
                    print(f"{len(rows)} frames", flush=True)

    detections = np.stack(detections).astype(np.float32)
    k = detections.shape[1]
    np.save(args.out_dir / "detections.npy", detections)
    with open(args.out_dir / "frames.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    meta = dict(height=args.height, width=args.width, k=k, n=len(rows), model=str(args.model),
                model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                sources=[str(p) for p in args.csv + args.parquet])
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"pool: {len(rows)} frames ({duplicates} duplicates skipped), K={k}, in {args.out_dir}")


if __name__ == "__main__":
    main()
