#!/usr/bin/env python3
"""Export the fan-out query's stage-2 classifier: DeiT on per-object crops, with its top-1 class as the output.

  crops [N, 3, S, S] (f32 RGB in [0, 1], CROP_RESIZE output) -> top1 [N, 2]: ImageNet class index, softmax probability

The ImageNet mean/std normalisation is part of the graph, so the query feeds CROP_RESIZE's output directly. NES maps the
two output values to two FLOAT32 fields, OUTPUT (label FLOAT32, prob FLOAT32). Only the batch dimension is dynamic.
The weights come from the local Hugging Face cache (facebook/deit-tiny-patch16-224 or -small-).

Usage: python export_stage2.py OUT.onnx [--model facebook/deit-tiny-patch16-224 --size 224]
"""

import argparse

import numpy as np
import onnx
import onnxruntime as ort
import torch
from transformers import AutoModelForImageClassification

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Top1(torch.nn.Module):
    def __init__(self, classifier: torch.nn.Module):
        super().__init__()
        self.classifier = classifier
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        logits = self.classifier(pixel_values=(crops - self.mean) / self.std).logits
        prob, label = torch.softmax(logits, dim=-1).max(dim=-1)
        return torch.stack([label.to(prob.dtype), prob], dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output")
    parser.add_argument("--model", default="facebook/deit-tiny-patch16-224")
    parser.add_argument("--size", type=int, default=224)
    args = parser.parse_args()

    classifier = AutoModelForImageClassification.from_pretrained(args.model, local_files_only=True, attn_implementation="eager")
    wrapper = Top1(classifier.float().eval()).eval()
    for p in wrapper.parameters():
        p.requires_grad_(False)
    torch.onnx.export(
        wrapper,
        torch.rand(1, 3, args.size, args.size),
        args.output,
        input_names=["crops"],
        output_names=["top1"],
        dynamic_axes={"crops": {0: "batch"}, "top1": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    # NES resolves every dynamic dimension except the batch to 1, so make sure the class dimension is pinned.
    exported = onnx.load(args.output)
    dims = exported.graph.output[0].type.tensor_type.shape.dim
    dims[1].Clear()
    dims[1].dim_value = 2
    onnx.checker.check_model(exported)
    onnx.save(exported, args.output)

    session = ort.InferenceSession(args.output, providers=["CPUExecutionProvider"])
    batch = torch.rand(5, 3, args.size, args.size)
    with torch.no_grad():
        expected = wrapper(batch).numpy()
    got = session.run(None, {"crops": batch.numpy()})[0]
    assert got.shape == (5, 2), got.shape
    assert np.array_equal(got[:, 0], expected[:, 0]), (got, expected)
    assert np.allclose(got[:, 1], expected[:, 1], atol=1e-4), np.abs(got - expected).max()
    single = np.concatenate([session.run(None, {"crops": batch[i : i + 1].numpy()})[0] for i in range(5)])
    assert np.array_equal(single[:, 0], got[:, 0]) and np.allclose(single[:, 1], got[:, 1], atol=1e-5)
    print(f"{args.output}: [N,3,{args.size},{args.size}] -> [N,2] (label, prob), torch and batch checks ok")


if __name__ == "__main__":
    main()
