"""Run a model the way the engine does: OpenVINO 2025.3 with the engine's compile properties.

The engine (nes-inference OpenVinoRuntimeBackend::compileProperties) compiles with execution mode ACCURACY, the LATENCY
hint and CPU pinning off, and its vcpkg OpenVINO is built with THREADING=SEQ (one thread per inference). The pip
OpenVINO uses TBB, so INFERENCE_NUM_THREADS=1 stands in for SEQ.

The engine does not run the ONNX file: CREATE MODEL converts it with `ovc --compress_to_fp16=False`
(nes-inference OpenVinoImporter), whose transformations change int8 (QDQ) numerics. So a model is converted here the
same way (openvino.convert_model, which applies the same conversion; saving with fp16 compression is a separate step
that is skipped). On the int8 YOLO and the 40-frame test stream this gives the engine's vehicle count on every frame,
with boxes within 3e-5 px (the ovc command line itself gave identical bits).

For fp32 models onnxruntime and OpenVINO agree to ~1e-5, but for int8 models they do not: on the test stream the int8
YOLO's vehicle count differed in 18 of 36 frames between onnxruntime and the engine, and still in 7 of 36 when OpenVINO
read the ONNX file without conversion. Anything that measures an int8 model's accuracy, or predicts the engine's output
for it, must therefore run it here.
"""

from pathlib import Path

import numpy as np

PROPERTIES = {"EXECUTION_MODE_HINT": "ACCURACY", "PERFORMANCE_HINT": "LATENCY", "ENABLE_CPU_PINNING": False,
              "INFERENCE_NUM_THREADS": 1}


class EngineModel:
    """A model compiled for a fixed batch size, as the engine compiles it for an operator's batch size."""

    def __init__(self, path: Path, batch: int = 1, threads: int = 1):
        import openvino as ov

        core = ov.Core()
        model = ov.convert_model(str(path)) if Path(path).suffix == ".onnx" else core.read_model(str(path))
        shape = model.input(0).get_partial_shape()
        model.reshape([batch] + [shape[i].get_length() for i in range(1, shape.rank.get_length())])
        self.batch = batch
        self.compiled = core.compile_model(model, "CPU", {**PROPERTIES, "INFERENCE_NUM_THREADS": threads})
        self.request = self.compiled.create_infer_request()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """x [n, ...] with n <= batch; pads to the batch size like the engine's batched operator."""
        n = len(x)
        if n < self.batch:
            x = np.concatenate([x, np.zeros((self.batch - n, *x.shape[1:]), x.dtype)])
        return self.request.infer({0: np.ascontiguousarray(x)})[0][:n].copy()

    def run(self, x: np.ndarray) -> np.ndarray:
        """Any number of inputs, in calls of the compiled batch size."""
        return np.concatenate([self(x[i : i + self.batch]) for i in range(0, len(x), self.batch)])
