"""Frame preprocessing shared by the pool builder and the generator.

A frame becomes the stage-1 model's input: center-cropped to the target aspect ratio (Waymo's
side cameras are 1920x886, the others 1920x1280), downscaled with INTER_AREA, RGB, CHW. The pool
stores it as uint8; the model input is that uint8 / 255 in f32, which is exactly what
to_model_input() computes, so a pool frame always yields the same tensor bytes.
"""

import base64

import cv2
import numpy as np


def decode_frame(jpeg: bytes, width: int, height: int) -> np.ndarray:
    """JPEG bytes -> uint8 [3, height, width] RGB."""
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("cannot decode frame")
    h, w = image.shape[:2]
    target = width / height
    if w / h > target:  # too wide: crop the sides
        crop = round(h * target)
        x0 = (w - crop) // 2
        image = image[:, x0 : x0 + crop]
    elif w / h < target:  # too tall: crop top and bottom
        crop = round(w / target)
        y0 = (h - crop) // 2
        image = image[y0 : y0 + crop]
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(image.transpose(2, 0, 1))


def to_model_input(frame_u8: np.ndarray) -> np.ndarray:
    """uint8 [3, H, W] -> f32 [3, H, W] in [0, 1]."""
    return frame_u8.astype(np.float32) / np.float32(255.0)


def to_csv_field(frame_u8: np.ndarray) -> str:
    """The frame as the query's source field: base64 of the f32 tensor bytes (decoded by FROM_BASE64)."""
    return base64.b64encode(to_model_input(frame_u8).tobytes()).decode("ascii")
