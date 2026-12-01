#!/usr/bin/env python3
"""Export the two detectors of the video cascade query as single-input, single-output ONNX graphs.

NES accepts one f32 input tensor and one f32 output tensor per model, so the detection
postprocessing is baked into the graph:

  stage 1 (YOLO26n, every frame):      images [N,3,H,W] -> persons [N,1]
  stage 2 (YOLO26s, flagged frames):   images [N,3,H,W] -> [persons, vehicles] [N,2]

A count is the number of the model's end-to-end (NMS-free, top-300) detections with a
confidence above --conf, the threshold Ultralytics' predict() applies by default. Vehicles are
the COCO classes car, motorcycle, bus and truck. Input is RGB, CHW, scaled to [0, 1], at a fixed
H x W (no letterbox: prepare_frames.py downscales the 1920x1280 Waymo frames by 4 to 480x320,
which keeps the aspect ratio and is a multiple of the stride 32). Only the batch dimension is
dynamic, so NES can batch both models; it resolves every other dynamic dimension to 1.

Usage (needs ultralytics, torch, onnx, onnxruntime):
  python export_models.py --out-dir models [--height 320 --width 480 --conf 0.25]
Weights (yolo26n.pt, yolo26s.pt) are downloaded by Ultralytics if they are not in the working dir.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.nn.modules import Detect

PERSON = 0
VEHICLES = (2, 3, 5, 7)  # car, motorcycle, bus, truck


class CountingDetector(torch.nn.Module):
    def __init__(self, detector: torch.nn.Module, conf: float, with_vehicles: bool):
        super().__init__()
        self.detector = detector
        self.conf = conf
        self.with_vehicles = with_vehicles

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        det = self.detector(images)  # [N, 300, 6]: x1, y1, x2, y2, conf, cls
        confident = det[..., 4] > self.conf
        cls = det[..., 5]
        counts = [(confident & (cls == PERSON)).sum(dim=1, keepdim=True)]
        if self.with_vehicles:
            vehicle = torch.zeros_like(confident)
            for c in VEHICLES:
                vehicle = vehicle | (cls == c)
            counts.append((confident & vehicle).sum(dim=1, keepdim=True))
        return torch.cat(counts, dim=1).float()


def load_detector(weights: str) -> torch.nn.Module:
    model = YOLO(weights).model.float().eval()
    model = model.fuse()
    for m in model.modules():
        if isinstance(m, Detect):
            # Same switches as Ultralytics' ONNX exporter. dynamic=False bakes the anchors for the
            # fixed H x W; the batch dimension stays dynamic through torch.onnx's dynamic_axes.
            m.export = True
            m.format = "onnx"
            m.dynamic = False
            m.max_det = 300
            m.xyxy = False
            m.shape = None
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def export(weights: str, out: Path, height: int, width: int, conf: float, with_vehicles: bool) -> None:
    detector = load_detector(weights)
    wrapper = CountingDetector(detector, conf, with_vehicles).eval()
    dummy = torch.rand(1, 3, height, width)
    torch.onnx.export(
        wrapper,
        dummy,
        str(out),
        input_names=["images"],
        output_names=["counts"],
        dynamic_axes={"images": {0: "batch"}, "counts": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    model = onnx.load(str(out))
    onnx.checker.check_model(model)

    # The ONNX graph must give the same counts as the PyTorch model, per sample and for a batch.
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    batch = torch.rand(3, 3, height, width)
    with torch.no_grad():
        expected = wrapper(batch).numpy()
    got = session.run(None, {"images": batch.numpy()})[0]
    single = np.concatenate([session.run(None, {"images": batch[i : i + 1].numpy()})[0] for i in range(3)])
    assert got.shape == (3, 2 if with_vehicles else 1), got.shape
    assert np.array_equal(got, expected) and np.array_equal(single, expected), (got, single, expected)
    print(f"{out}: input [N,3,{height},{width}] -> output {list(got.shape[1:])}, batch check ok")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--stage1-weights", default="yolo26n.pt")
    parser.add_argument("--stage2-weights", default="yolo26s.pt")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    export(args.stage1_weights, args.out_dir / "yolo26n_persons.onnx", args.height, args.width, args.conf, False)
    export(args.stage2_weights, args.out_dir / "yolo26s_counts.onnx", args.height, args.width, args.conf, True)


if __name__ == "__main__":
    main()
