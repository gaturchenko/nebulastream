# Video fan-out: controlled per-object load for the adaptive inference optimizer

The planned query detects objects with YOLO26n on every frame, unnests the detections (one tuple
per object), crops each one and classifies it with a small transformer (DeiT). The load on the
second inference operator is the stage-1 **fan-out** (objects per frame) times the frame rate.
The full two-stage query runs in NES (see below). This directory holds the
data side, real frames resampled so that the fan-out follows an experiment's schedule, and the stage-1 check.

## Pieces

| File | Purpose |
|---|---|
| `frames.py` | Shared preprocessing. ffmpeg decodes the video and letterboxes each frame to 480x320: scaled with the area filter to fit (1280x720 -> 480x270), padded with gray 114 centered, RGB CHW uint8. The model input is uint8/255 as f32, and the source field is base64 of those bytes. |
| `export_stage1.py` | YOLO26n -> `[N,3,320,480] -> [N,32,6]` (x1, y1, x2, y2, conf, cls; top 32 by confidence, NMS-free). The output shape is pinned, because NES resolves non-batch dynamic dimensions to 1. |
| `build_pool.py` | Runs stage 1 (onnxruntime) once per frame of a video range and stores the frames (uint8) with the full model output and their video position. |
| `fanout_generator.py` | Schedule -> frame sequence. Each slot gets a target fan-out and a real pool frame with exactly that count. Writes a log, a CSV, or serves paced TCP to a NES TCP source. |
| `schedules/example.json` | One phase of each kind. |
| `schedules/test_stream.json` | The stream of `video_fanout_stage2.test`: 40 recorded frames, one every 4 s from video second 100. |
| `gen_stage1_test.py` | Writes a systest: stage 1 in NES, then UNNEST, then the fan-out filter, with the pool's onnxruntime detections as the expected rows. |
| `compare_stage1.py` | Compares that query's sink output with the expected rows within a tolerance: the same fan-out per frame, rows within `--atol`. systest's exact comparison flags ~1e-5 OpenVINO/onnxruntime noise. |
| `check_crops.py` | `write` emits a stage 1 + UNNEST + CROP_RESIZE systest (no expected rows); `compare` checks its sink output against torchvision `roi_align(aligned=True, sampling_ratio=1)` on the same frames and boxes. |
| `export_stage2.py` | Exports stage 2: DeiT (tiny/small, from the local HF cache) with the ImageNet normalisation inside, `[N,3,224,224] -> [N,2]` (top-1 ImageNet class, softmax probability). |
| `check_stage2.py` | `write` emits the full two-stage query (no expected rows); `compare` recomputes stage 2 per output row in onnxruntime from the engine's boxes, and checks that several runs (e.g. batch sizes) hold the same rows; `regression` writes `video_fanout_stage2.test` from an output `compare` accepted. |
| `video_fanout_stage2.test` | The query as a systest with expected rows: stage 1 unbatched, DeiT-tiny in batches of 4, on the 40-frame Bellevue stream `test_stream.csv` (fan-out 0 to 14, 147 vehicles). |
| `requirements.txt` | Python packages of the scripts. |
| `reference_labels.py` | Reference detections (YOLO26x at 1280, GPU) for a pool, and stage 1's precision/recall/fan-out error against them. |
| `sweep_stage2.py` | Stage-2 cost sweep: constant fan-out k x stage-2 batch size b x DeiT tiny/small, timed with systest `-b` on one worker thread (`single-node-1thread.yaml`); stage-2 cost = full query minus a no-stage-2 baseline. |

## Data and environment

- **Video:** the City of Bellevue traffic videos (https://github.com/City-of-Bellevue/TrafficVideoDataset). The
  first one is `Bellevue_Bellevue_NE8th__2017-09-11_07-08-31.mp4`: the NE 8th intersection from above, H.264
  1280x720, 30 FPS, 1 h (107,975 frames), with a timestamp burnt into the bottom rows.
- **`~/data/adaptive-baseline/`** is the systest `--data` directory and holds the video, `model/`
  (`yolo26n_top32.onnx`, `deit_tiny_top1.onnx`, `deit_small_top1.onnx`), `pool/` (see "The pool"), the test stream
  `test_stream.csv` (94 MB) with its generator log, `sweep/` with the Bellevue sweep (streams included, 376 MB)
  and `sweep_waymo/` with the Waymo sweep results.
- **Python:** `requirements.txt` lists the packages the scripts import, at the versions they were run with
  (CPU wheels of torch and torchvision suffice: `--index-url https://download.pytorch.org/whl/cpu`).
  `frames.py` needs `ffmpeg` and `ffprobe` on PATH.
  `export_stage1.py` takes the YOLO26n weights (`--weights`, ultralytics downloads `yolo26n.pt` if missing);
  `export_stage2.py` reads DeiT from the local Hugging Face cache.
- **ovc:** the docker image ships ovc 2025.3, the version `CREATE MODEL` requires; no host venv is needed for systest.

## UNNEST

```sql
SELECT timestamp, cls, conf, x1, y1, x2, y2
FROM UNNEST(detections, (x1 FLOAT32, y1 FLOAT32, x2 FLOAT32, y2 FLOAT32, conf FLOAT32, cls FLOAT32),
    MODEL_INFERENCE(detect, (SELECT timestamp, FROM_BASE64(frameBase64) AS frame FROM camera)))
WHERE conf > FLOAT32(0.25) AND (cls = FLOAT32(2) OR cls = FLOAT32(3) OR cls = FLOAT32(5) OR cls = FLOAT32(7))
```

- **Syntax:** `UNNEST(field, (col TYPE, ...), input)`. The input is a stream name, a `(subquery)`, a
  `MODEL_INFERENCE(...)` or another `UNNEST(...)`.
- **Input:** `field` must be NOT NULL VARSIZED and holds rows packed back to back in the declared
  layout: fixed-size types, no padding, machine byte order.
- **Output:** one record per complete row, carrying the input's other fields plus the row columns,
  which are always NOT NULL. Trailing bytes that don't fill a row are ignored, and the unnested
  field is dropped.
- **Execution:** one in-pipeline Nautilus loop. Rows are read in place, and other fields (e.g. the
  frame) pass by reference.
- **Tests:** `nes-systests/operator/unnest/Unnest.test` and `nes-systests/inference/InferModelUnnest.test`.

The fan-out filter (classes, confidence) is applied when the stream is generated, so it is an
experiment parameter: `--classes`, `--conf`, or the schedule's `filter`. The default is the
vehicles car, motorcycle, bus and truck at conf > 0.25.

## CROP_RESIZE

```sql
CROP_RESIZE(frame, UINT32(3), UINT32(320), UINT32(480), x1, y1, x2, y2, UINT32(224), UINT32(224))
```

- **Plugin** `nes-plugins/Functions/CropResize`, no new dependency. Arguments: a VARSIZED FLOAT32 CHW tensor, its
  channels/height/width, the box in pixel coordinates, and the output height/width. Returns a VARSIZED FLOAT32
  `[C, outH, outW]` tensor.
- **Sampling:** bilinear at half-pixel positions (`x = x1 + (j + 0.5)(x2 - x1)/outW - 0.5`), the convention of
  `cv2.resize` and `roi_align(aligned=True, sampling_ratio=1)`. Positions outside the image are clamped to the edge.
- **Per record:** all arguments may be fields, e.g. the UNNEST row's box. A size that does not match the declared
  shape, a dimension outside 1..65536 or a non-finite box fails the query with `InvalidTensorShape` (3016).
- Normalisation (e.g. ImageNet mean/std) is left to the stage-2 model, which keeps the function generic.

## The two-stage query

```sql
CREATE MODEL detect ('model/yolo26n_top32.onnx') INPUT (frame VARSIZED) OUTPUT (detections VARSIZED);
CREATE MODEL classify ('model/deit_tiny_top1.onnx') INPUT (crop VARSIZED) OUTPUT (label FLOAT32, prob FLOAT32);

SELECT timestamp, x1, y1, x2, y2, label, prob
FROM MODEL_INFERENCE(classify,
    (SELECT timestamp, x1, y1, x2, y2,
            CROP_RESIZE(frame, UINT32(3), UINT32(320), UINT32(480), x1, y1, x2, y2, UINT32(224), UINT32(224)) AS crop
     FROM UNNEST(detections, (x1 FLOAT32, y1 FLOAT32, x2 FLOAT32, y2 FLOAT32, conf FLOAT32, cls FLOAT32),
         MODEL_INFERENCE(detect, (SELECT timestamp, FROM_BASE64(frameBase64) AS frame FROM camera)))
     WHERE conf > FLOAT32(0.25) AND (cls = FLOAT32(2) OR cls = FLOAT32(3) OR cls = FLOAT32(5) OR cls = FLOAT32(7))))
```

- Models: `model/deit_tiny_top1.onnx` (23 MB), `model/deit_small_top1.onnx` (88 MB), in the fan-out data directory.
- **Plan (systest's two-node topology):** stage 1 runs on the source node. The sink node runs Scan -> UNNEST -> filter
  -> CROP_RESIZE -> stage 2 in a single pipeline. Each incoming buffer carries about one frame (the frame travels with
  its detections), so with INTRA_BUFFER batching, stage 2's batches hold the crops of one frame: min(fan-out, b)
  crops, padded to b. Fan-out therefore sets the batch that is actually reachable.
- **Per-stage batch size:** `CREATE MODEL ... SET (n AS INFERENCE.BATCH_SIZE)` sets a model's batch size; without it
  (or with `1`) the model runs unbatched. `check_stage2.py write --batch-detect 1 --batch-classify 8`
  emits these clauses, which keeps stage 1 unbatched (no padding) while stage 2 is batched.
- **Test:** `video_fanout_stage2.test` runs the query with stage 1 at `SET (1 ...)` and stage 2 at `SET (4 ...)`. Its
  sink holds timestamp and label only: the labels equal onnxruntime on every crop, while boxes and probabilities differ
  from it by ~1e-4, more than systest's float tolerance. The expected rows are the engine's, after `check_stage2.py
  compare` confirmed them against onnxruntime. Run it from the repository root, with the fan-out data directory as
  `--data` (the systest binary resolves `test_stream.csv` and the models there). To rebuild it, e.g. for another
  stream: generate the stream, run `check_stage2.py write` and `compare` on it, then `check_stage2.py regression`
  with the accepted sink output:

  ```
  D=~/data/adaptive-baseline
  docker run --rm -u $(id -u):$(id -g) -v $PWD:/tmp/nebulastream -v $D:$D -w /tmp/nebulastream \
    nebulastream/nes-development:local cmake-build-release-docker/nes-systests/systest/systest \
    -t /tmp/nebulastream/scripts/benchmarking/adaptive/video_fanout/video_fanout_stage2.test --data $D --workingDir /tmp/fanout_wd
  ```

## Stage-2 cost sweep

The sweep ran first on the Waymo pool and again on the Bellevue pool; both results are below.
`prepare` generates the streams from a frame pool (see "The pool"); `run` and `summarize` only need the data
directory. The results below are kept in `~/data/adaptive-baseline/sweep/` (`results.csv`, the per-k
`BenchmarkResults_k*.json`, schedules and generator logs; the streams were not kept).

```sh
D=<data directory holding pool/ and model/>
python -I sweep_stage2.py prepare $D --ks 1 2 4 8 --frames 40     # streams + one test per k in $D/sweep/
python -I sweep_stage2.py run $D --build cmake-build-release-docker --rounds 2
python -I sweep_stage2.py summarize $D                            # $D/sweep/results.csv
```

- **Topology:** one worker with one worker thread, so a query's pipelines run one after another and its time is the
  sum of its stages. Stage 1 is pinned to batch size 1, and stage 2 is set per query with `SET (b AS INFERENCE.BATCH_SIZE)`.
- **What is timed:** systest benchmark mode keeps the best of `--rounds` rounds of each query's execution. It only
  times passing queries, so the sinks emit one timestamp per detection and the expected rows come from the generator
  log. Label correctness is checked separately by `check_stage2.py`.
- **OpenVINO threading:** the vcpkg OpenVINO is built with `THREADING=SEQ` (commit 7904e4eef4), so every inference
  runs on exactly one core, the worker thread's. On one x86 core DeiT gains little from batching (OpenVINO alone:
  tiny 50.9 -> 47.0 ms/crop from b=1 to b=8, small 167 -> 160). The batching gain measured earlier (1.67x for tiny at
  b=8) was with 8 OpenVINO threads. TBB threading is planned to return, which will change these numbers.

### Bellevue (2026-12-01, same setup as the Waymo run below)

Stage-2 time per crop in ms (baseline ~2.2-2.5 s for 40 frames). Results in `~/data/adaptive-baseline/sweep/`.

| DeiT-tiny | b=1 | b=2 | b=4 | b=8 | b=16 |
|---|---|---|---|---|---|
| k=1 | 66.8 | 125.0 | 190.9 | 339.7 | 752.0 |
| k=2 | 61.8 | 61.8 | 97.5 | 184.6 | 385.1 |
| k=4 | 59.7 | 58.6 | **45.7** | 92.2 | 182.6 |
| k=8 | 58.5 | 59.8 | 46.4 | **44.6** | 89.2 |

| DeiT-small | b=1 | b=2 | b=4 | b=8 | b=16 |
|---|---|---|---|---|---|
| k=1 | 196.2 | 336.5 | 603.5 | 1210.0 | 2456.1 |
| k=2 | 199.1 | **158.9** | 295.6 | 592.9 | 1265.9 |
| k=4 | 189.5 | 159.1 | **158.3** | 336.3 | 654.3 |
| k=8 | 186.8 | **152.4** | 166.1 | 171.6 | 341.7 |

- The same structure as on Waymo: stage-2 time = frames x ceil(k/b) x t(b), padding costs linearly once b > k, and
  full batches give tiny ~1.3x (b >= 4) and small ~1.2x (b >= 2).
- All values are ~10% above the Waymo run. Stage 2's cost does not depend on the crops' content (fixed 224x224
  input), so this is measurement noise of the laptop (another job installed packages during k = 1 and 2), not the
  dataset; the same goes for small at k = 8, where b = 4 and 8 come out slower than b = 2. Numbers for the paper need
  more rounds on a quiet machine.

### Waymo (2026-12-01, release docker build, laptop i7-14700HX, 40 frames per k, best of 2 rounds)

Stage-2 time per crop in ms (full query minus the baseline of ~2.2 s, i.e. ~55 ms per frame for stage 1, UNNEST and
CROP_RESIZE):

| DeiT-tiny | b=1 | b=2 | b=4 | b=8 | b=16 |
|---|---|---|---|---|---|
| k=1 | 54.5 | 108.6 | 167.5 | 336.0 | 697.4 |
| k=2 | 55.8 | 55.4 | 86.7 | 179.8 | 367.9 |
| k=4 | 53.7 | 53.4 | **40.8** | 81.4 | 162.1 |
| k=8 | 53.0 | 52.9 | **40.7** | **40.7** | 80.9 |

| DeiT-small | b=1 | b=2 | b=4 | b=8 | b=16 |
|---|---|---|---|---|---|
| k=1 | 174.9 | 303.8 | 577.7 | 1176.2 | 2523.0 |
| k=2 | 181.9 | **143.5** | 286.4 | 592.6 | 1171.6 |
| k=4 | 166.9 | 141.5 | **140.1** | 279.0 | 564.3 |
| k=8 | 165.9 | 140.9 | 140.0 | **139.9** | 282.0 |

- A batch holds the crops of one frame and is padded to b, so a call costs t(b) however many crops it holds:
  stage-2 time = frames x ceil(k/b) x t(b). Padding dominates as soon as b > k (b=16 at k=8 doubles the cost).
- With full batches the per-crop cost is tiny 53 (b=1, 2) -> 40.7 ms (b>=4), 1.30x; small 166 -> 140 ms (b>=2), 1.19x.
  The best b is the largest one that the fan-out fills: b = k up to the point where t(b)/b stops falling.
- Single-core OpenVINO (THREADING=SEQ), so these gains will change once TBB returns. Results in `~/data/adaptive-baseline/sweep_waymo/`.

## Schedule

```json
{"fps": 10, "seed": 1, "filter": {"classes": [2, 3, 5, 7], "conf": 0.25},
 "phases": [
   {"duration_s": 20, "dist": "const",   "k": 3},
   {"duration_s": 20, "dist": "bimodal", "low": 0, "high": 6, "p_high": 0.5},
   {"duration_s": 20, "dist": "poisson", "mean": 3},
   {"duration_s": 30, "dist": "poisson", "mean": {"ramp": [1, 10]}},
   {"duration_s": 40, "dist": "poisson", "mean": {"sin": {"mean": 5, "amplitude": 4, "period_s": 20}}},
   {"dist": "recorded", "camera": "bellevue_ne8th", "start_s": 0, "duration_s": 60}]}
```

- **Distributions:** `const` (a fractional k is rounded stochastically), `poisson`, `uniform`,
  `bimodal`. Any parameter can be a number, a `ramp` or a `sin`.
- **`recorded`:** replays a camera's real frame order, which is the real fan-out trace, from video second
  `start_s` for `duration_s`. At a schedule `fps` below the video's 30, it takes every round(30 / fps)-th frame, so
  the replay keeps real time (a 30 FPS replay needs about two worker threads for stage 1 alone, at ~55 ms per frame
  on one core).
- **Clamping:** a target the pool cannot meet is clamped to the nearest available count, and the
  summary reports it.
- **Repeats:** within a count, frames are drawn in a shuffled cycle, so a frame repeats only once
  its count bucket is used up. The summary reports the number of distinct frames.

```sh
P=<data directory>/pool
python -I fanout_generator.py $P schedules/example.json                      # plan + summary only
python -I fanout_generator.py $P schedules/example.json --log run.log.csv --serve 9100
python -I fanout_generator.py $P schedules/example.json --log run.log.csv --csv stream.csv
```

## The pool (2026-12-01)

```sh
D=~/data/adaptive-baseline
python -I build_pool.py $D/pool --model $D/model/yolo26n_top32.onnx \
  --video $D/Bellevue_Bellevue_NE8th__2017-09-11_07-08-31.mp4 --camera bellevue_ne8th --start 0 --duration 300
```

- **Frames:** the first 5 minutes of NE 8th, all 9,000 frames (4.1 GB, ~5 min to build on the laptop). Camera name
  `bellevue_ne8th`, `position` = frame index in the video.
- **Vehicle fan-out at conf 0.25** (fan-out: frames):
  `0:1214 1:717 2:1501 3:1301 4:1020 5:886 6:725 7:482 8:348 9:244 10:195 11:150 12:128 13:58 14:29 15:2`
  (mean 3.9). Counts 0-12 are well supported. The traffic lights drive it: the per-second mean moves between 0 and
  ~13, with empty stretches (e.g. video seconds 121-137) and peaks of 8-14 lasting tens of seconds; at 30 FPS the
  count changes in only ~37% of consecutive frames.
- **Preprocessing:** letterbox, not the center crop to 3:2 used for Waymo, which would cut off the left lanes and the
  right road (crop: mean 4.5, range 0-13). At conf 0.15 the fan-out reaches 27 (mean 7.2), as distant vehicles have
  low confidence at 480x320; persons are almost absent at 7 a.m.
- **Earlier Waymo pool** (2026-11-27, deleted 2026-12-01): 4,955 frames from 5 validation segments x 5 cameras,
  center-cropped to 3:2; vehicle fan-out 0-14 with most frames at 0-2. The stage-2 sweep below used it.

## Accuracy against a reference detector (2026-12-01)

No ground truth exists for the videos, so `reference_labels.py detect` runs YOLO26x at imgsz 1280 on the original
frames of the pool (GPU, ~14 min for 9,000 frames, decoding-bound) and `evaluate` matches stage 1 against it
(conf > 0.25 both, IoU >= 0.5). Result in `~/data/adaptive-baseline/reference/yolo26x_1280.npz`.

| Class | Stage 1 per frame | Reference per frame | Precision | Recall |
|---|---|---|---|---|
| vehicle | 3.9 | 12.5 | 0.86 | 0.27 |
| person | 0.01 | 1.9 | 0.25 | 0.001 |
| bicycle | 0 | 0.03 (2.2% of frames, 24 of 300 s) | - | 0 |

- **Stage 1 misses small objects.** Vehicle recall by size (square root of the box area at 480x270): 0.00 below
  8 px, 0.02 at 8-12, 0.30 at 12-16, 0.53 at 16-24, 0.71 at 24-40 px; 38% of the reference's vehicles are below 12 px.
  Large vehicles it misses are mostly found below conf 0.25 (median IoU 0.9 with a stage-1 box at conf > 0.05). Boxes
  align with the reference within 0.5 px, so the coordinate mapping is right.
- **Persons are everywhere, but tiny:** in 93% of frames, median height 9.5 px at 480x270. Bicycles: median 13.7 px.
- With the reference at conf > 0.5 vehicle recall is 0.35; with stage 1 at conf > 0.15 it is 0.40 at precision 0.70.

## Validated

On Bellevue (2026-12-01, `test_stream.csv`, 40 frames, fan-out 0 to 14):
- The pool's onnxruntime fan-out equals OpenVINO's (docker image, 2025.3) on all 9,000 frames.
- Stage 1 + UNNEST in NES: 147 rows, the same fan-out on every frame, differences at most 8e-6 in confidence and
  3.1e-5 px in boxes (`compare_stage1.py`).
- Full two-stage query: 147 rows, all labels equal onnxruntime, probabilities within 6.8e-5; stage 2 at b = 1 and
  b = 4 give the same rows (`check_stage2.py compare`). `video_fanout_stage2.test` passes (release build).

On Waymo (before the switch):

- On a 120-frame mixed schedule, stage 1 (onnxruntime) on every generated frame reproduces the
  logged fan-out: 0 mismatches. The timestamps match, and the TCP stream is byte-identical to the
  CSV.
- Stage 1 + UNNEST in NES on a 40-frame generated stream (2026-11-30): 205 rows, as expected; the
  fan-out is identical on every frame; the largest differences are 3e-6 in confidence and 2e-4 px
  in box coordinates (`compare_stage1.py`).
- CROP_RESIZE on the same 40 frames (2026-11-30): all 205 crops at 224x224 match torchvision's
  `roi_align` within 2.5e-5 (pixel values in 0..1), using the engine's own boxes (`check_crops.py`).
- Full two-stage query on the same 40 frames with DeiT-tiny (2026-11-30): 205 rows. All labels equal onnxruntime
  on the same crops, and probabilities agree within 6e-5. Runs at the former global `inference_batch_size` 1, 2, 4 and 8 give the
  same rows (`check_stage2.py`). With stage 1 pinned to 1 and stage 2 to 1/2/4/8 via `SET`, the plan has
  `InferModelPhysicalOperator` on the source node and `BatchInferModelPhysicalOperator` (b > 1) on the sink node, and
  the rows are again identical and equal onnxruntime. `video_fanout_stage2.test` (stage 2 at b = 4) passes
  (2026-12-01, release build).
- TCP pacing is exact at 20 and 100 FPS (encoding costs ~6 ms per frame, so roughly 160 FPS is the
  limit).
