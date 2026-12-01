#!/usr/bin/env python3
"""Export the fan-out query's stage-1 detector: YOLO26n with its top-K detections as one output.

  images [N, 3, H, W] (f32 RGB in [0, 1]) -> detections [N, K, 6]: x1, y1, x2, y2, conf, cls

Boxes are in input pixels (x in [0, W), y in [0, H)). Rows are YOLO26's end-to-end (NMS-free)
detections in descending confidence, cut to the first K; the query unnests them and keeps the rows
that pass its class and confidence filter. NES takes the output as one VARSIZED field
(K * 6 * 4 bytes). Only the batch dimension is dynamic.

Usage: python export_stage1.py OUT.onnx [--k 32 --height 320 --width 480 --weights yolo26n.pt]
"""

import argparse

import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.nn.modules import Detect


class TopK(torch.nn.Module):
    def __init__(self, detector: torch.nn.Module, k: int):
        super().__init__()
        self.detector = detector
        self.k = k

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.detector(images)[:, : self.k, :]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output")
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--weights", default="yolo26n.pt")
    args = parser.parse_args()

    model = YOLO(args.weights).model.float().eval().fuse()
    for m in model.modules():
        if isinstance(m, Detect):  # the switches of Ultralytics' ONNX exporter; anchors baked for H x W
            m.export, m.format, m.dynamic, m.max_det, m.xyxy, m.shape = True, "onnx", False, 300, False, None
    for p in model.parameters():
        p.requires_grad_(False)
    wrapper = TopK(model, args.k).eval()
    torch.onnx.export(
        wrapper,
        torch.rand(1, 3, args.height, args.width),
        args.output,
        input_names=["images"],
        output_names=["detections"],
        dynamic_axes={"images": {0: "batch"}, "detections": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    # The slice's extent is constant, but the exporter declares it symbolically; NES resolves every
    # dynamic dimension except the batch to 1, so pin it.
    exported = onnx.load(args.output)
    dims = exported.graph.output[0].type.tensor_type.shape.dim
    dims[1].Clear()
    dims[1].dim_value = args.k
    dims[2].Clear()
    dims[2].dim_value = 6
    onnx.checker.check_model(exported)
    onnx.save(exported, args.output)

    session = ort.InferenceSession(args.output, providers=["CPUExecutionProvider"])
    batch = torch.rand(3, 3, args.height, args.width)
    with torch.no_grad():
        expected = wrapper(batch).numpy()
    got = session.run(None, {"images": batch.numpy()})[0]
    assert got.shape == (3, args.k, 6), got.shape
    assert np.allclose(got, expected, atol=1e-3), np.abs(got - expected).max()
    print(f"{args.output}: [N,3,{args.height},{args.width}] -> [N,{args.k},6], batch check ok")


if __name__ == "__main__":
    main()
