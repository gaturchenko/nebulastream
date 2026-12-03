#!/usr/bin/env python3
"""Static int8 quantization of the query's models, for the precision knob (fp32 vs int8).

Each model is quantized with onnxruntime's quantize_static into QDQ format: weights int8 per channel, activations
uint8, inputs and outputs stay f32. NES runs QDQ models as they are (OpenVINO folds the QDQ pairs into int8 kernels), so
an int8 variant is registered like any model and the query does not change. Only the compute-heavy operators are
quantized (Conv, MatMul, Gemm); the rest stays f32, in particular stage 1's box decoding and top-k and the softmax
of DeiT's attention and output.

Calibration data comes from outside every test range:
  stage 1  frames of the --calib-video files (default the 07:08 video) from minute 5 on, one every --calib-every
           seconds, --calib-count in total split evenly over the videos, letterboxed like the pool
           (frames.video_frames); the evaluation sets use minutes 35-55
  stage 2  crops of stage2/train (stage2_reference.py, minutes 5-35 of the 07:08 video)
With the default, the calibration is from a morning video only; int8's accuracy loss then grows at other times of day
(README, step 3a), and calibrating on all four videos shows how much of that is avoidable.

After quantizing, a sanity check compares int8 with fp32 in the engine's runtime (engine_runtime.py, OpenVINO with
the engine's conversion and settings; onnxruntime's int8 differs from it) on held-out data (pool frames, stage2/test
crops): stage-1 vehicle counts and boxes, stage-2 labels. The accuracy against the reference comes later.

Outputs next to the fp32 models: model/<name>_int8.onnx.

Usage: python quantize_models.py DATA [--models stage1 tiny small] [--calib-count 200] [--method percentile]
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

sys.path.insert(0, str(Path(__file__).resolve().parent))  # frames.py, also under python -I
from engine_runtime import EngineModel
from frames import STAGE1_HEIGHT, STAGE1_MODEL, STAGE1_WIDTH, to_model_input, video_frames

MODELS = {"stage1": STAGE1_MODEL, "tiny": "model/deit_tiny_vehicle5.onnx", "small": "model/deit_small_vehicle5.onnx"}
VEHICLES = [2, 3, 5, 7]
METHODS = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
           "entropy": CalibrationMethod.Entropy}


class Reader(CalibrationDataReader):
    def __init__(self, name: str, batches):
        self.name, self.batches = name, iter(batches)

    def get_next(self):
        batch = next(self.batches, None)
        return None if batch is None else {self.name: batch}


def stage1_calibration(args):
    per_video = args.calib_count // len(args.calib_video)
    for video in args.calib_video:
        frames = video_frames(video, STAGE1_WIDTH, STAGE1_HEIGHT, start_s=300, sample_fps=1 / args.calib_every)
        for _, (_, frame) in zip(range(per_video), frames):
            yield to_model_input(frame)[None]


def stage2_calibration(args):
    z = np.load(args.data / "stage2/train.npz")
    n = len(z["label"])
    crops = np.memmap(args.data / "stage2/train.u8", np.uint8, "r", shape=(n, 3, 224, 224))
    for i in np.sort(np.random.default_rng(0).choice(n, min(args.calib_count, n), replace=False)):
        yield (crops[i].astype(np.float32) / np.float32(255))[None]


def check_stage1(fp32: Path, int8: Path, data: Path, frames: int = 300) -> dict:
    meta = json.loads((data / "pool/meta.json").read_text())
    pool = np.memmap(data / "pool/frames.u8", np.uint8, "r", shape=(meta["n"], 3, meta["height"], meta["width"]))
    models = [EngineModel(m) for m in (fp32, int8)]
    diff, ious = [], []
    for i in np.linspace(0, meta["n"] - 1, frames).astype(int):
        x = to_model_input(pool[i])[None]
        a, b = (m(x)[0] for m in models)
        a, b = (d[(d[:, 4] > 0.25) & np.isin(d[:, 5], VEHICLES)] for d in (a, b))
        diff.append(len(b) - len(a))
        for box in a[:, :4]:
            if len(b):
                x1, y1 = np.maximum(box[:2], b[:, :2]).T
                x2, y2 = np.minimum(box[2:], b[:, 2:4]).T
                inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
                union = (box[2] - box[0]) * (box[3] - box[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
                ious.append(float((inter / union).max()))
    diff, ious = np.array(diff), np.array(ious)
    return dict(frames=frames, mean_count_change=float(diff.mean()), frames_with_other_count=float((diff != 0).mean()),
                fp32_boxes_matched_iou05=float((ious >= 0.5).mean()), median_iou=float(np.median(ious)))


def check_stage2(fp32: Path, int8: Path, data: Path) -> dict:
    z = np.load(data / "stage2/test.npz")
    n = len(z["label"])
    crops = np.memmap(data / "stage2/test.u8", np.uint8, "r", shape=(n, 3, 224, 224))
    models = [EngineModel(m, batch=8) for m in (fp32, int8)]
    labels = [np.concatenate([m.run(crops[i:i + 64].astype(np.float32) / np.float32(255))[:, 0]
                              for i in range(0, n, 64)]) for m in models]
    return dict(crops=n, label_agreement=float((labels[0] == labels[1]).mean()),
                fp32_vs_reference=float((labels[0] == z["label"]).mean()),
                int8_vs_reference=float((labels[1] == z["label"]).mean()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--calib-video", type=Path, nargs="+",
                        default=[Path.home() / "data/adaptive-baseline/Bellevue_Bellevue_NE8th__2017-09-11_07-08-31.mp4"])
    parser.add_argument("--calib-count", type=int, default=200)
    parser.add_argument("--calib-every", type=float, default=7.0, help="seconds between stage-1 calibration frames")
    parser.add_argument("--method", default="percentile", choices=list(METHODS))
    parser.add_argument("--suffix", default="_int8")
    parser.add_argument("--check-only", action="store_true", help="only run the sanity check on existing int8 models")
    args = parser.parse_args()

    for key in args.models:
        fp32 = args.data / MODELS[key]
        int8 = fp32.with_name(fp32.stem + args.suffix + ".onnx")
        start = time.time()
        if not args.check_only:
            with tempfile.TemporaryDirectory() as tmp:
                prepared = Path(tmp) / "prepared.onnx"
                quant_pre_process(str(fp32), str(prepared), skip_symbolic_shape=True)
                reader = Reader("images", stage1_calibration(args)) if key == "stage1" else Reader(
                    "crops", stage2_calibration(args))
                quantize_static(str(prepared), str(int8), reader, quant_format=QuantFormat.QDQ,
                                activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                                op_types_to_quantize=["Conv", "MatMul", "Gemm"],
                                calibrate_method=METHODS[args.method],
                                extra_options={"ActivationSymmetric": False, "WeightSymmetric": True})
        check = check_stage1(fp32, int8, args.data) if key == "stage1" else check_stage2(fp32, int8, args.data)
        size = int8.stat().st_size / fp32.stat().st_size
        print(f"{int8.name}: {time.time() - start:.0f} s, {size:.0%} of the fp32 size; "
              + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in check.items()), flush=True)


if __name__ == "__main__":
    main()
