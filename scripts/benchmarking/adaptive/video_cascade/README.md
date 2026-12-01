# Video cascade: first baseline query of the adaptive inference optimizer

A two-stage video query whose second inference operator sees a varying input rate, although
the camera's rate is fixed:

```
camera (Waymo camera_1, 10 FPS)
  -> FROM_BASE64(frame)                         f32 RGB CHW 3x320x480, pre-decoded offline
  -> MODEL_INFERENCE(YOLO26n -> person count)   every frame
  -> WHERE candidates >= 1
  -> MODEL_INFERENCE(YOLO26s -> persons, vehicles)   only frames that show a person
  -> sink
```

On camera_1 (991 frames, 5 segments of ~20 s), 474 frames (48%) reach stage 2. The share per
segment is 0.03 / 0.81 / 0.98 / 0.00 / 0.78, and stage 2's input swings between 0 and 10
frames/s within seconds (`reference.py` prints the per-second trace).

## Files

| File | Purpose |
|---|---|
| `export_models.py` | YOLO26n/s (COCO, Ultralytics) -> ONNX with the counting baked in: one f32 input `[N,3,320,480]`, one output (`[N,1]` persons, `[N,2]` persons + vehicles). Confidence > 0.25. The batch dimension is dynamic and checked against PyTorch. |
| `prepare_frames.py` | Waymo CSV (timestamp, base64 JPEG) -> `timestamp,base64(f32 tensor)`. 1920x1280 -> 480x320 INTER_AREA. About 2.5 MB per line, 2.4 GB for camera_1. |
| `reference.py` | The same cascade in onnxruntime: expected rows and the stage-2 rate trace. |
| `gen_test.py` | Writes the systest file. `--reference` adds the expected rows. `--source tcp` replaces the file source with a TCP source. `--config` adds GlobalConfiguration lines. |
| `replay_frames.py` | TCP server that paces the frames at `--fps` (by frame index, because the Waymo timestamps jump between segments). |
| `video_cascade_camera1.test` | The generated test for all of camera_1, with its 474 expected rows. |

## Running

The data directory used so far is
`~/PycharmProjects/nes-inference-datasets-models/unstructured/Waymo/cascade/`. It holds the frames
(`camera_1_480x320.csv`, plus a 40-frame `_sub40` smoke subset) and `model/*.onnx`. Paths in the
test are relative to systest's `--data`.

```sh
D=~/PycharmProjects/nes-inference-datasets-models/unstructured/Waymo/cascade
docker run --rm -v $PWD:/tmp/nebulastream -v $D:$D -w /tmp/nebulastream nebulastream/nes-development:local \
  cmake-build-debug-docker/nes-systests/systest/systest \
  -t scripts/benchmarking/adaptive/video_cascade/video_cascade_camera1.test --data $D --workingDir /tmp/cascade_wd

# paced (TCP): start the replay server first, in the same network namespace
python3 gen_test.py $D/camera1_tcp.test --frames camera_1_480x320.csv --reference $D/camera_1_reference.csv --source tcp
python3 replay_frames.py $D/camera_1_480x320.csv --port 9100 --fps 10 &   # then run systest on camera1_tcp.test
```

## Validated (2026-11-27, debug docker build at 3695e66db4)

The global `--optimizer inference_batch_size` used below was removed on 2026-12-01; the batch size is now declared
per model with `CREATE MODEL ... SET (n AS INFERENCE.BATCH_SIZE)`.

- File source, all of camera_1: PASSED. All 474 rows are identical to onnxruntime (OpenVINO
  ACCURACY mode).
- `--optimizer inference_batch_size=4`: correct on the subset, but about 3x slower (15.6 s vs
  5.3 s). On all of camera_1 it hits the 300 s query timeout. A frame is ~2.5 MB, so an input
  buffer holds about one tuple, and intra-buffer batching zero-pads every call to the batch size.
  This is a real case where batching must not be chosen statically.
- TCP source paced at 10 FPS, subset: PASSED.

## Not done yet

- No latency instrumentation. The sink records only results.
- Only camera_1 has been prepared. The other cameras cover the same segments from other angles.
- Stage 1 and stage 2 run at the same 480x320 resolution, so the cost gap comes from the model
  size only (YOLO26n 5.4 vs YOLO26s 20.7 GFLOPs at 640).
