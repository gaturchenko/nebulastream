# Video fan-out: controlled per-object load for the adaptive inference optimizer

The planned query detects objects with YOLO26n on every frame, unnests the detections (one tuple
per object), crops each one and classifies it with a small transformer (DeiT). The load on the
second inference operator is the stage-1 **fan-out** (objects per frame) times the frame rate.
The full two-stage query runs in NES (see below). This directory holds the
data side, real frames resampled so that the fan-out follows an experiment's schedule, and the stage-1 check.

## What we have learned for the optimizer (2026-12-03, Pi results 2026-12-10)

The evidence is in the sections below (stage-2 sweep, accuracy, precision knob steps 1-5, the Raspberry Pi). Scope:
one query, one camera (four times of day), the x86 laptop and a Raspberry Pi 4 (the full query and model timings);
stage-2 weights are interim.

**Overload is predictable.**
- A one-thread cost profile predicts multi-thread capacity within ~10% (1-8 threads) on x86: capacity ~ threads /
  (per-frame base cost + fan-out x stage-2 cost per crop). Whether a configuration keeps up at a rate can be computed.
- On the Pi capacity does not scale linearly with the threads, and fp32 scales worst: 4 threads give 2.3x in fp32
  and 2.9-3.0x with int8 stage 2. A one-thread profile there needs a per-device scaling factor, and int8's gain grows
  with the threads (stage 2: 1.38x on 1 thread, 1.76x on 4).
- The load signal is cheap: stage-2 load = frame rate x fan-out. The fan-out swings 0-18 within seconds (traffic
  lights) and its mean differs by hour (~1 at night, ~12 at noon); the engine observes it as UNNEST's output rows.

**What a knob buys depends on the fan-out and the hardware.**
- Batching only pays when the fan-out fills the batch: the effective batch is min(fan-out, b), padding costs
  linearly beyond it, so b should track the fan-out distribution. Its 1.2-1.3x on x86 comes from amortizing the
  engine's per-call overhead, not from the kernels; on the Pi batching makes fp32 slower per crop.
- int8's speedup is a per-model, per-device number: 1.9-2.8x on x86, roughly independent of the batch size; on the
  Pi stage 1 is slower in int8 (0.85x) and stage 2 gains 1.2-1.9x, depending on the batch size.
- On x86 batching and int8 compose multiplicatively (DeiT-tiny int8 at b = 4 is 2.7x faster than fp32 at b = 1).
- So the optimizer needs a cost profile per (model, device), which takes minutes per model to collect.
- The Pi runs the full query 8-14x slower than the laptop: ~1 frame/s at fan-out 8 on all 4 cores even with int8.

**int8's accuracy cost: free in stage 2, condition-dependent in stage 1.**
- Stage 2: int8 costs <= 0.01 accuracy at every time of day, so fp32 is dominated there and int8 should be the
  default rather than a switch; stage 2's real accuracy knob is the model size (small beats tiny by 0.03-0.15).
- Stage 1: int8 loses ~1% of recall in daylight, ~3-4% in the evening and ~7.5% at night, even when calibrated on all
  four videos. Admissibility is not a static profile entry: it needs a per-condition profile or a runtime estimate.
- Accuracy and load are coupled: end-to-end accuracy ~ stage-1 recall x stage-2 accuracy (stage 1 dominates), and a
  stage-1 loss also lowers stage 2's load. An accuracy constraint must be propagated through the query.
- Here, the hours where stage-1 int8 costs most (night) have the least traffic and don't need it.
- In the full query int8 stage 1 adds ~0-3% capacity on x86 (unexplained) and costs 10-14% on the Pi: for this query
  it is not worth its accuracy cost on either machine.
- **int8's accuracy profile carried over between the devices; its individual outputs did not.** fp32 stage 1 gives
  identical detections on x86 and the Pi. int8 stage 1 flips 6-16% of the boxes, so up to 65% of frames get another
  vehicle count, yet recall and precision stay within ~0.01 of x86. So accuracy may be profiled on one device (one
  model, two devices so far), but exact int8 results are device-specific: expected test rows, results compared across
  nodes, and a query moved to another device see other objects. This refines Vulcan's assumption that the hardware
  does not affect accuracy: true for the aggregate, not for the outputs of quantized models.

**Practical constraints.**
- Worker memory scales with threads x frame and crop sizes: the default 256 MiB fails at 4 threads. int8 shrinks the
  weights 3-4x but not the frames and crops.
- Accuracy must be measured in the engine's exact runtime (engine_runtime.py); int8 outputs shift slightly with the
  batch size and with the device, and near-ties flip. Systests of int8 queries need expected rows per platform.

**Implied decision rule, per operator:** first the levers that cost no accuracy (batching up to what the fan-out
fills, stage-2 int8 as the default), then those that cost accuracy, ranked by capacity gained per accuracy lost, within
the query's accuracy budget under the current conditions; undo them with hysteresis when the predicted load falls
below capacity.

**Open:** the cost of a switch (redeploy, compile), hence the hysteresis; latency under a paced rate replay; why int8
stage 1 adds nothing in the full query; batching under the real, varying fan-out; why fp32 scales poorly on the Pi
(memory bandwidth or the shared L2 cache?) and whether a cost model per device absorbs it; retrained stage-2 models;
the reference's reliability at night; whether the device independence of int8 accuracy holds for stage 2 and other
devices.

## Pieces

| File | Purpose |
|---|---|
| `frames.py` | Shared preprocessing. ffmpeg decodes the video and letterboxes each frame to the stage-1 input size 640x384 (`STAGE1_WIDTH`/`STAGE1_HEIGHT`, which every script reads): scaled with the area filter to fit (1280x720 -> 640x360), padded with gray 114 centered, RGB CHW uint8. The model input is uint8/255 as f32, and the source field is base64 of those bytes. |
| `export_stage1.py` | YOLO26n -> `[N,3,384,640] -> [N,32,6]` (x1, y1, x2, y2, conf, cls; top 32 by confidence, NMS-free). The output shape is pinned, because NES resolves non-batch dynamic dimensions to 1. |
| `build_pool.py` | Runs stage 1 (onnxruntime) once per frame of a video range and stores the frames (uint8) with the full model output and their video position. |
| `fanout_generator.py` | Schedule -> frame sequence. Each slot gets a target fan-out and a real pool frame with exactly that count. Writes a log, a CSV, or serves paced TCP to a NES TCP source. |
| `schedules/example.json` | One phase of each kind. |
| `schedules/test_stream.json` | The stream of `video_fanout_stage2.test`: 40 recorded frames, one every 4 s from video second 100. |
| `gen_stage1_test.py` | Writes a systest: stage 1 in NES, then UNNEST, then the fan-out filter, with the pool's onnxruntime detections as the expected rows. |
| `compare_stage1.py` | Compares that query's sink output with the expected rows within a tolerance: the same fan-out per frame, rows within `--atol`. systest's exact comparison flags ~1e-5 OpenVINO/onnxruntime noise. |
| `check_crops.py` | `write` emits a stage 1 + UNNEST + CROP_RESIZE systest (no expected rows); `compare` checks its sink output against torchvision `roi_align(aligned=True, sampling_ratio=1)` on the same frames and boxes. |
| `export_stage2.py` | Exports stage 2: DeiT (tiny/small, from the local HF cache) with the ImageNet normalisation inside, `[N,3,224,224] -> [N,2]` (top-1 ImageNet class, softmax probability). |
| `check_stage2.py` | `write` emits the full two-stage query (no expected rows); `compare` recomputes stage 2 per output row in onnxruntime from the engine's boxes, and checks that several runs (e.g. batch sizes) hold the same rows; `regression` writes `video_fanout_stage2.test` from an output `compare` accepted. |
| `video_fanout_stage2.test` | The query as a systest with expected rows: stage 1 unbatched, DeiT-tiny in batches of 4, on the 40-frame Bellevue stream `test_stream.csv` (fan-out 0 to 14, 200 vehicles). |
| `requirements.txt` | Python packages of the scripts. |
| `reference_labels.py` | Reference detections (YOLO26x at 1280, GPU) for a pool, and stage 1's precision/recall/fan-out error against them. |
| `stage2_reference.py` | Stage-2 reference labels (SigLIP zero-shot on full-resolution crops) and training crops for a video range. |
| `finetune_stage2.py` | Fine-tunes DeiT on those crops and reports agreement with the reference; the checkpoint exports with `export_stage2.py --model DIR`. |
| `quantize_models.py` | Static int8 (QDQ) variants of the query's models, with a sanity check against fp32 in the engine's runtime. |
| `engine_runtime.py` | Runs a model exactly as the engine does (ovc conversion, OpenVINO 2025.3, engine compile settings); needed for int8. |
| `time_precision.py` | Single-core time of every model in fp32 and int8 per batch size, in the engine's runtime. |
| `stage2_accuracy.py` | Stage-2 model variants against the SigLIP reference per evaluation window, in the engine's runtime. |
| `capacity_test.py` | Capacity of the query per precision configuration and worker-thread count, against the cost model. |
| `compare_devices.py` | Stage-1 accuracy against the reference on x86 and on the Pi, and how much the two devices' detections agree. |
| `pi/run_capacity.sh`, `pi/run_eval.sh` | Drivers on the Pi (in `~/adaptive`): the capacity test per thread count, and stage-1 detections of the evaluation windows. |
| `sweep_stage2.py` | Stage-2 cost sweep: constant fan-out k x stage-2 batch size b x DeiT tiny/small, timed with systest `-b` on one worker thread (`single-node-1thread.yaml`); stage-2 cost = full query minus a no-stage-2 baseline. |

## Data and environment

- **Video:** the City of Bellevue traffic videos (https://github.com/City-of-Bellevue/TrafficVideoDataset). The
  first one is `Bellevue_Bellevue_NE8th__2017-09-11_07-08-31.mp4`: the NE 8th intersection from above, H.264
  1280x720, 30 FPS, 1 h (107,975 frames), with a timestamp burnt into the bottom rows.
- **`~/data/adaptive-baseline/`** is the systest `--data` directory and holds the video, `model/`
  (`yolo26n_640x384_top32.onnx`, `deit_tiny_top1.onnx`, `deit_small_top1.onnx`), `pool/` (see "The pool"), the test stream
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
CROP_RESIZE(frame, UINT32(3), UINT32(384), UINT32(640), x1, y1, x2, y2, UINT32(224), UINT32(224))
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
CREATE MODEL detect ('model/yolo26n_640x384_top32.onnx') INPUT (frame VARSIZED) OUTPUT (detections VARSIZED);
CREATE MODEL classify ('model/deit_tiny_top1.onnx') INPUT (crop VARSIZED) OUTPUT (label FLOAT32, prob FLOAT32);

SELECT timestamp, x1, y1, x2, y2, label, prob
FROM MODEL_INFERENCE(classify,
    (SELECT timestamp, x1, y1, x2, y2,
            CROP_RESIZE(frame, UINT32(3), UINT32(384), UINT32(640), x1, y1, x2, y2, UINT32(224), UINT32(224)) AS crop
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

Measured with stage 1 at 480x320, before the switch to 640x384; stage 2's per-crop cost does not depend on it.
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
  the replay keeps real time (a 30 FPS replay needs about three worker threads for stage 1 alone, at ~80 ms per frame
  on one core at 640x384).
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
python -I build_pool.py $D/pool --model $D/model/yolo26n_640x384_top32.onnx \
  --video $D/Bellevue_Bellevue_NE8th__2017-09-11_07-08-31.mp4 --camera bellevue_ne8th --start 0 --duration 300
```

- **Frames:** the first 5 minutes of NE 8th, all 9,000 frames at 640x384 (6.2 GB). Camera name
  `bellevue_ne8th`, `position` = frame index in the video.
- **Vehicle fan-out at conf 0.25** (fan-out: frames):
  `0:481 1:540 2:628 3:977 4:1353 5:1138 6:842 7:685 8:577 9:564 10:367 11:237 12:179 13:139 14:117 15:91 16:60
  17:23 18:2` (mean 5.55; at 480x320 it was 0-15, mean 3.9). Counts 0-16 are well supported. The traffic lights
  drive it: the per-second mean moves between 0 and ~15, with empty stretches (e.g. video seconds 121-137) and peaks of 8-14 lasting tens of seconds; at 30 FPS the
  count changes in only ~37% of consecutive frames (measured at 480x320).
- **Preprocessing:** letterbox, not the center crop to 3:2 used for Waymo, which would cut off the left lanes and the
  right road (at 480x320 crop: mean 4.5, range 0-13, letterbox: mean 3.9). At conf 0.15 the 480x320 fan-out reached 27
  (mean 7.2), as distant vehicles have low confidence; persons are almost absent at 7 a.m.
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

The table and the notes below are for the original stage 1 (YOLO26n at 480x320); the switch to 640x384 follows
from the candidates below.

- **Stage 1 misses small objects.** Vehicle recall by size (square root of the box area at 480x270): 0.00 below
  8 px, 0.02 at 8-12, 0.30 at 12-16, 0.53 at 16-24, 0.71 at 24-40 px; 38% of the reference's vehicles are below 12 px.
  Large vehicles it misses are mostly found below conf 0.25 (median IoU 0.9 with a stage-1 box at conf > 0.05). Boxes
  align with the reference within 0.5 px, so the coordinate mapping is right.
- **Persons are everywhere, but tiny:** in 93% of frames, median height 9.5 px at 480x270. Bicycles: median 13.7 px.
- With the reference at conf > 0.5 vehicle recall is 0.35; with stage 1 at conf > 0.15 it is 0.40 at precision 0.70.

### Stage-1 candidates (2026-12-02)

`reference_labels.py detect --model W:IMGSZ ...` runs candidates on the same frames; `evaluate --candidate` scores them.
Vehicle recall/precision vs the reference (conf > 0.25 both), single-core OpenVINO time of the top-32 ONNX export:

| Candidate | All sizes | Side >= 16 px | Side >= 24 px | Vehicles/frame | 1-thread time |
|---|---|---|---|---|---|
| YOLO26n 480x320 (until 2026-12-02) | 0.27 / 0.87 | 0.51 / 0.79 | 0.60 / 0.79 | 3.9 | 38 ms |
| YOLO26n 640x384 (stage 1 since 2026-12-02) | 0.40 / 0.90 | 0.68 / 0.87 | 0.72 / 0.88 | 5.6 | 61 ms |
| YOLO26s 480x320 | 0.44 / 0.87 | 0.69 / 0.86 | 0.71 / 0.82 | 6.4 | 135 ms |

The ultralytics run of YOLO26n at 480 reproduces the pool's ONNX numbers (recall 0.273, 3.91 per frame). No frame has
more than 28 detections above conf 0.15, so the top-32 output never truncates. Candidate exports are in
`~/data/adaptive-baseline/model/candidates/`. Reference and candidate boxes are stored in original-frame pixels and
mapped into the pool's letterbox by `evaluate`, so they stay valid for any stage-1 input size.

Stage 1 is YOLO26n at 640x384 since 2026-12-02: it gains ~0.15 recall over 480x320 for 1.6x the time, and matches
YOLO26s at 480x320 for medium and large vehicles at less than half its cost. The input size is a fixed part of the
query, not an optimizer knob; the model (n vs s) at a fixed input size remains one.

## Stage 2: reference labels and fine-tuning (2026-12-02, first attempt)

- **Task:** 5 vehicle types: passenger car, pickup truck, van, bus, truck. Car and SUV are one class (the reference
  cannot tell them apart from above); a motorcycle prompt only attracted dark cars, and stage 1 found no motorcycles.
- **Reference:** `stage2_reference.py` runs stage 1 on sampled frames, cuts each vehicle from the full-resolution frame
  (10% margin) and labels it zero-shot with SigLIP so400m (prompts car, SUV, pickup truck, van, bus, truck; car + SUV
  summed). It also stores the 224x224 crop as CROP_RESIZE cuts it from the 640x384 frame, for training.
  93% of labels have probability >= 0.6. Data: `~/data/adaptive-baseline/stage2/`.
- **Splits (1 frame/s):** test = minutes 0-5 (1,658 vehicles: car 1239, pickup 210, van 148, bus 6, truck 55);
  train = minutes 5-35 (11,040: car 9245, pickup 830, van 437, bus 173, truck 355).
- **`finetune_stage2.py`** (GPU, minutes per run): agreement with the reference on the test split

| Model, training | Accuracy | Balanced accuracy | Recall car / pickup / van / bus / truck |
|---|---|---|---|
| DeiT-tiny, hard labels, lr 1e-4, 8 epochs (best epoch 3) | 0.80 | 0.55 | 0.85 / 0.55 / 0.88 / 0.17 / 0.29 |
| DeiT-tiny, soft labels, lr 3e-5, 4 epochs | 0.75 | 0.46 | 0.84 / 0.56 / 0.43 / 0.17 / 0.31 |
| DeiT-small, soft labels, lr 3e-5, 4 epochs | 0.80 | 0.47 | 0.88 / 0.66 / 0.59 / 0.00 / 0.20 |

  Hard labels overfit (loss 0.02 at epoch 8, test accuracy flat at ~0.84). The training set has few distinct
  vehicles (a car stays in view for several seconds) and the test split has one bus (6 crops) and 55 truck crops,
  so balanced accuracy is noisy. Next: more and more varied video for training and testing.
- **Exported** (2026-12-02, `export_stage2.py --model CHECKPOINT`): `model/deit_tiny_vehicle5.onnx` (tiny, hard labels)
  and `model/deit_small_vehicle5.onnx` (small, soft labels); same `[N,2]` output (class index 0-4, probability), so
  the query is unchanged. On the test crops they reproduce the table above exactly. In the engine, on
  `test_stream.csv` (200 vehicles), both give labels equal to onnxruntime on every crop (probabilities within
  7.4e-5), identical at stage-2 batch sizes 1 and 4. Their cost per crop equals the ImageNet models' (only the head
  shrinks from 1000 to 5 outputs), so the stage-2 sweep applies to them unchanged.

## Precision knob: int8 models (2026-12-02, step 1)

`quantize_models.py` quantizes the three query models statically into QDQ (int8 weights per channel, uint8
activations, f32 inputs and outputs; only Conv/MatMul/Gemm, so YOLO's box decoding and DeiT's softmaxes stay f32).
Calibration: 200 frames of the 07:08 video from minute 5 on (one every 7 s) for stage 1, 200 crops of `stage2/train`
for stage 2, all outside the test ranges. Percentile calibration beats min-max (stage 1: -0.18 vs -0.41 vehicles
per frame against fp32 in onnxruntime); entropy came out identical to min-max. Outputs:
`model/yolo26n_640x384_top32_int8.onnx`, `model/deit_tiny_vehicle5_int8.onnx`, `model/deit_small_vehicle5_int8.onnx`
(26-31% of the fp32 size).

- **int8 must be evaluated with the engine's runtime.** `engine_runtime.py` converts a model like `CREATE MODEL`
  (`ovc --compress_to_fp16=False`, here `openvino.convert_model`) and compiles it with the engine's settings (ACCURACY,
  LATENCY, pinning off, one thread). On the test stream it reproduces the engine's int8 stage 1 on every frame (boxes
  within 3e-5 px). onnxruntime's int8 differs (vehicle count in 18 of 36 frames), and so does OpenVINO reading the ONNX
  file without conversion (7 of 36). `gen_stage1_test.py --model` and `check_stage2.py compare --engine-batch B` use it.
- **int8 results depend slightly on the batch size:** with int8 DeiT-tiny in the engine, batch sizes 1 and 4 give the
  same labels but probabilities differ (median 0.003, max 0.087); fp32 was identical across batch sizes.
- **int8 is sensitive to tiny input differences:** recomputing stage 2 on roi_align crops (~1e-5 from CROP_RESIZE)
  flips 2 of 192 labels, both near-ties (probability 0.35-0.43).
- **Sanity check against fp32, in the engine's runtime** (held-out: 300 pool frames, 1,658 test crops):

| Model | int8 vs fp32 | Agreement with the reference, fp32 -> int8 |
|---|---|---|
| YOLO26n 640x384 | -0.25 vehicles per frame (count differs in 53% of frames); 91% of fp32 boxes matched, median IoU 0.95 | (measured in step 3) |
| DeiT-tiny vehicle5 | same label on 97.5% of crops | 0.795 -> 0.783 |
| DeiT-small vehicle5 | same label on 94.3% of crops | 0.799 -> 0.796 |

### Step 2: fp32 vs int8 time (2026-12-03)

`time_precision.py` times every (model, precision, batch size) in the engine's runtime on one thread, 3 interleaved
rounds, median per call (laptop i7-14700HX with AVX-VNNI; browser and mail running). Time per item in ms (frame for
YOLO, crop for DeiT); results in `~/data/adaptive-baseline/precision/timing.csv`.

| Model | fp32, b=1 / 4 / 16 | int8, b=1 / 4 / 16 | int8 speedup |
|---|---|---|---|
| YOLO26n 640x384 | 78.9 / 75.8 / 78.5 | 40.6 / 40.2 / 40.8 | 1.9x at every b |
| DeiT-tiny | 49.3 / 48.6 / 48.9 | 24.1 / 23.6 / 23.9 | 2.05x at every b |
| DeiT-small | 170.9 / 168.8 / 162.2 | 64.3 / 66.9 / 67.2 | 2.4-2.7x |

- int8 roughly halves the compute of every model, at every batch size: the speedup is a per-model constant.
- Batching barely changes the per-item cost of the model itself on one core (within ~5%). The 1.3x the engine sweep
  measured for DeiT-tiny at b >= 4 therefore comes mostly from amortizing the engine's per-call overhead (~10 ms per
  call at b = 1), not from the kernels. So int8 (2x) is the stronger lever per operator, and batching's gain depends on
  the per-call overhead; the in-engine int8 speedup at b = 1 is lower than 2x by that overhead. To be confirmed in the
  engine.
- Round-to-round spread is up to ~20% (other applications running); YOLO fp32 came out at 79 ms against 61 ms in the
  earlier one-off measurement.

**On the Raspberry Pi 4** (Cortex-A72, no int8 dot-product instructions; same script and settings, OpenVINO 2025.3
in `~/adaptive/venv`, 2 rounds, not throttled), ms per item:

| Model | fp32, b=1 / 4 | int8, b=1 / 4 | int8 speedup, b=1 / 4 |
|---|---|---|---|
| YOLO26n 640x384 | 513 / 527 | 603 / 615 | 0.85x / 0.86x |
| DeiT-tiny | 299 / 333 | 258 / 254 | 1.16x / 1.31x |
| DeiT-small | 975 / 1301 | 702 / 685 | 1.39x / 1.90x |

- int8 makes stage 1 *slower* on the Pi, so there it is never worth its accuracy cost; stage 2 gains 1.2-1.9x instead
  of 2.1-2.8x on x86.
- On the Pi, fp32 gets slower per item with batching (DeiT-small 975 -> 1301 ms per crop at b = 4) while int8 does
  not, so the int8 speedup depends on the batch size there. Both knobs' effects depend on the hardware.

### In the engine: fp32 vs int8 per stage (2026-12-03)

`sweep_stage2.py --dir precision_sweep --ks 4 8 --frames 40 --batches 1 4 8 --models tiny tiny_int8 small small_int8
--stage1 fp32 int8`, one worker thread, best of 3 rounds. Results: `~/data/adaptive-baseline/precision_sweep/`.

Stage 1 only (one row per frame, includes reading the source and FROM_BASE64): fp32 96-99 ms per frame, int8 65 ms
(1.5x; the model alone is 1.9x faster, ~20-25 ms per frame is outside the model).

Stage 2, ms per crop at k = 8 (k = 4 agrees within ~10% where the batch is full):

| Model | fp32 b=1 / 4 / 8 | int8 b=1 / 4 / 8 | int8 speedup at b=1 / 4 |
|---|---|---|---|
| DeiT-tiny | 63.3 / 49.6 / 49.1 | 30.5 / 23.7 / 24.3 | 2.08x / 2.09x |
| DeiT-small | 201.6 / 166.7 / 171.8 | 75.5 / 59.6 / 60.5 | 2.67x / 2.80x |

- **The two knobs compose multiplicatively:** batching gains 1.2-1.3x in both precisions, int8 2.1x (tiny) and 2.7-2.8x
  (small) at every batch size; DeiT-tiny int8 at b = 4 is 2.7x faster than fp32 at b = 1. Padding (b > k) costs as
  before.
- **The per-call overhead is not a constant.** At b = 1 the engine adds ~14 ms per call to fp32 DeiT-tiny over the bare
  model (63.3 vs 49.3 ms) but only ~6 ms to int8 (30.5 vs 24.1), and almost nothing at b = 4. A likely cause: between
  two inferences the engine does other work (UNNEST, CROP_RESIZE, the next buffer), which evicts the model's weights
  from the caches, while the Python loop calls back to back with warm caches. Batching would then amortize the weight
  reload, and int8's 4x smaller weights reload faster. Not verified yet.

### Step 3a: stage-1 accuracy, fp32 vs int8, by time of day (2026-12-03)

Evaluation sets (`~/data/adaptive-baseline/eval/<hhmm>/`, built by `eval/run.sh`): minutes 35-55 of each video at
1 frame/s (1,200 frames; for 07:08 outside all training and calibration data), stage 1 fp32 (`pool/`), stage 1 int8 in
the engine's runtime (`reference_labels.py engine`), and the YOLO26x reference at 1280. Vehicle recall / precision
against the reference (conf > 0.25), all sizes and sides >= 16 px:

| Video | Vehicles per frame (stage 1 / reference) | Recall fp32 -> int8, all | Recall fp32 -> int8, >= 16 px | Precision fp32 -> int8, >= 16 px |
|---|---|---|---|---|
| 00:08 night | 0.95 / 1.33 | 0.473 -> 0.438 | 0.596 -> 0.546 | 0.670 -> 0.715 |
| 07:08 morning | 9.92 / 20.56 | 0.444 -> 0.444 | 0.601 -> 0.595 | 0.914 -> 0.922 |
| 12:08 noon | 12.46 / 34.04 | 0.335 -> 0.334 | 0.542 -> 0.538 | 0.890 -> 0.900 |
| 18:08 evening | 9.47 / 24.73 | 0.348 -> 0.341 | 0.508 -> 0.487 | 0.910 -> 0.906 |

- **int8's accuracy cost depends on the conditions:** it loses 1% (relative) of the >= 16 px recall in the morning and
  at noon, 4% in the evening and 8% at night. The int8 model was calibrated on morning frames only, so part of this
  may be calibration rather than int8 itself.
- **Load and int8's cost move in opposite directions here:** the hours with the most vehicles (noon, morning) lose
  least, and the night, which loses most, has about one vehicle per frame and would not need int8.
- At night stage 1's precision is low (0.67): headlights and reflections; the reference is likely less reliable too.

**Recalibrated on all four videos** (`quantize_models.py --models stage1 --suffix _int8_mixed --calib-video
DATA/Bellevue_*.mp4`, 50 frames each from minutes 5-28): recall for >= 16 px, fp32 / int8 morning-calibrated / int8
mixed: night 0.596 / 0.546 / 0.551, morning 0.601 / 0.595 / 0.598, noon 0.542 / 0.538 / 0.538, evening 0.508 / 0.487 /
0.494. The mixed calibration keeps the vehicle count within ~2% of fp32 at every time of day, but the night still loses
~7.5% of its recall (and precision drops to 0.64): the night loss is not a calibration artifact.

### Step 3b: stage-2 accuracy, fp32 vs int8, by time of day (2026-12-03)

`stage2_reference.py --name eval_<hhmm>` labels the crops of the evaluation windows (from fp32 stage 1's boxes, so
stage 1's errors are left out) and `stage2_accuracy.py` scores the models in the engine's runtime at b = 4 (8 threads;
2,000 random crops per window, all 1,142 at night). Accuracy against the SigLIP reference; balanced accuracy is noisy
(few buses and trucks per window). Results: `~/data/adaptive-baseline/stage2/accuracy.csv`.

| Window | Tiny fp32 / int8 | Small fp32 / int8 | Labels changed by int8, tiny / small |
|---|---|---|---|
| 00:08 night | 0.677 / 0.679 | 0.827 / 0.821 | 1.6% / 3.7% |
| 07:08 morning | 0.756 / 0.754 | 0.840 / 0.842 | 1.8% / 4.5% |
| 12:08 noon | 0.736 / 0.728 | 0.768 / 0.765 | 1.7% / 4.0% |
| 18:08 evening | 0.759 / 0.750 | 0.839 / 0.833 | 2.5% / 3.5% |

- **In stage 2 int8 costs at most 0.01 of accuracy at any time of day**, night included, while it is 2.1x (tiny) and
  2.8x (small) faster in the engine. fp32 is therefore dominated in stage 2: the precision switch is a real decision
  only in stage 1, and stage 2's real knob is the model (tiny vs small).
- **Model size matters far more than precision:** small beats tiny by 0.03 (noon) to 0.15 (night); int8 small (~60 ms
  per crop at b = 4) is more accurate than fp32 tiny (~50 ms) everywhere. The stage-2 models are the interim ones
  trained on morning data only, which likely explains tiny's weak night.

### Step 5: capacity with several worker threads (2026-12-03)

`capacity_test.py` runs the query on 120 frames with 8 vehicles each, file source at full speed (frames / time is the
capacity), DeiT-tiny at b = 4, 4 GiB worker memory (the default 256 MiB runs out of unpooled memory from 4 threads on:
a frame is ~3 MB decoded plus 8 crops of 0.6 MB). Predicted = threads / one-thread cost per frame from the precision
sweep (fp32/fp32 497 ms, fp32/int8 290 ms, int8/int8 260 ms). Frames per second, measured / predicted:

| Threads | fp32 / fp32 | fp32 / int8 | int8 / int8 |
|---|---|---|---|
| 1 | 2.21 / 2.01 | 3.75 / 3.44 | 3.69 / 3.85 |
| 2 | 3.97 / 4.02 | 6.76 / 6.89 | 6.77 / 7.69 |
| 4 | 7.95 / 8.05 | 13.54 / 13.78 | 13.62 / 15.39 |
| 8 | 14.88 / 16.10 | 25.59 / 27.55 | 26.38 / 30.77 |

- **The one-thread cost model predicts the capacity within ~10% up to 8 threads**, and capacity scales almost
  linearly with the threads, so the overload point of a configuration is computable: e.g. at 10 frames/s with 8
  vehicles each, 4 threads overload in fp32 (7.95) and keep up with int8 stage 2 (13.5).
- **int8 in stage 2 gives 1.7x capacity end to end** (at every thread count).
- **int8 in stage 1 adds almost nothing in the full query** (+0-3%), although stage 1 alone runs 1.5x faster in
  int8 and the model predicts +12%. Not explained yet; together with its accuracy cost (step 3a), int8 stage 1 is not
  worth it in this query on this machine either.

### On the Raspberry Pi 4 (2026-12-10)

The ARM build of this branch (`scripts/arm-build`, release, libc++ shipped in `lib/`) in `~/adaptive/{bin,lib}` on the
Pi. systest there needs ovc 2025.3 on PATH (`~/adaptive/venv/bin`), an explicit `--clusterConfig` (the default
topology path is the build machine's) and `--ignoreDisableConfigFile`; it cannot create its default log directory,
which is harmless. `video_fanout_stage2.test` passes on the Pi (two-node topology, 200 rows, 141 s).

**Capacity** (`pi/run_capacity.sh 1 2 4`): the step-5 stream and queries, 1.5 GiB worker memory (the Pi has 3.7 GiB),
not throttled. The int8/int8 query needs its own expected rows, because int8 YOLO finds other vehicles on ARM (76 of
120 frames have another count; 963 vehicles against 964): `capacity_k8_pi.test` takes them from the Pi's own output.
systest `-b` writes `BenchmarkResults.json` only if every query passes. Results:
`~/data/adaptive-baseline/capacity_pi/`. Frames per second (speedup over 1 thread):

| Threads | fp32 / fp32 | fp32 / int8 | int8 / int8 |
|---|---|---|---|
| 1 | 0.268 | 0.371 | 0.320 |
| 2 | 0.473 (1.77x) | 0.693 (1.87x) | 0.599 (1.87x) |
| 4 | 0.609 (2.27x) | 1.073 (2.89x) | 0.962 (3.00x) |

- The Pi is 8-14x slower than the laptop (4 threads: 7.95 / 13.5 / 13.6 frames/s there).
- int8 stage 2 gains 1.38x on one thread (x86: 1.70x) and 1.76x on four, because fp32 stops scaling: 2.27x on four
  threads against 2.9-3.0x with int8 stage 2. A guess: fp32's 3.5x larger weights hit the memory bandwidth or the
  shared L2 cache. Not checked.
- int8 stage 1 costs 10-14% capacity, as its model timing (0.85x) predicts.

**Stage-1 accuracy on both devices** (`pi/run_eval.sh` on the step-3a windows, engine runtime, then
`compare_devices.py`; results `~/data/adaptive-baseline/eval/pi_vs_x86.csv`). Vehicles against the YOLO26x reference,
x86 / Pi:

| Window | Model | Recall >= 16 px | Precision >= 16 px | Frames with another count | x86 boxes the Pi finds |
|---|---|---|---|---|---|
| 00:08 | fp32 | .596 / .596 | .670 / .670 | 0% | 100% |
| | int8 | .546 / .533 | .715 / .704 | 17% | 88% |
| | int8 mixed | .551 / .547 | .644 / .647 | 25% | 84% |
| 07:08 | fp32 | .601 / .601 | .914 / .914 | 0% | 100% |
| | int8 | .595 / .596 | .922 / .924 | 56% | 94% |
| | int8 mixed | .598 / .597 | .912 / .913 | 58% | 94% |
| 12:08 | fp32 | .542 / .542 | .890 / .890 | 0% | 100% |
| | int8 | .538 / .540 | .900 / .898 | 65% | 94% |
| | int8 mixed | .538 / .535 | .890 / .891 | 63% | 94% |
| 18:08 | fp32 | .508 / .508 | .910 / .910 | 0% | 100% |
| | int8 | .487 / .488 | .906 / .903 | 63% | 93% |
| | int8 mixed | .494 / .494 | .899 / .898 | 64% | 92% |

- fp32 is device-independent: every box is the same.
- int8 depends on the device box by box: the kernels differ (x86 has AVX-VNNI integer kernels, the A72 has no int8
  dot product), and quantization turns their small arithmetic differences into whole rounding steps, which flip
  detections near the confidence threshold in both directions.
- The accuracy does not move: recall and precision stay within 0.004 in 7 of 8 int8 cases; plain int8 at night loses
  0.013 recall on the Pi, within the noise of ~1,200 reference boxes. int8's accuracy cost against fp32 is the same on
  both devices.

## Validated

On Bellevue with stage 1 at 640x384 (2026-12-02, `test_stream.csv`, 40 frames, fan-out 0 to 14, 200 vehicles):
- The pool's onnxruntime detections give the same recall/precision against the reference as the ultralytics
  candidate run (0.402 / 0.905, 5.55 vehicles per frame).
- Stage 1 + UNNEST in NES: 200 rows, the same fan-out on every frame, differences at most 1.4e-5 in confidence and
  6.1e-5 px in boxes (`compare_stage1.py`).
- Full two-stage query: 200 rows, all labels equal onnxruntime, probabilities within 1e-4; stage 2 at b = 1 and
  b = 4 give the same rows (`check_stage2.py compare`). `video_fanout_stage2.test` passes (release build).

On Bellevue with stage 1 at 480x320 (2026-12-01): the pool's onnxruntime fan-out equalled OpenVINO's on all 9,000
frames; stage 1 + UNNEST and the full query matched onnxruntime as above (147 rows).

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
