"""Frame preprocessing shared by the pool builder and the generator.

A video frame becomes the stage-1 model's input by letterboxing: ffmpeg scales it (area filter) to fit the model's
width x height with its aspect ratio kept, pads the rest with YOLO's gray (114) centered, and emits RGB. A Bellevue
frame (1280x720) becomes 480x270 with 25 rows of padding above and below at the default 480x320. The pool stores
the frame as uint8 CHW; the model input is that uint8 / 255 in f32, which is exactly what to_model_input() computes,
so a pool frame always yields the same tensor bytes.
"""

import base64
import json
import subprocess
from pathlib import Path

import numpy as np

PAD_GRAY = 114


def probe(video: Path) -> dict:
    """Width, height, frame rate and frame count of the video's first stream."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,avg_frame_rate,nb_frames", "-of", "json", str(video)],
                         capture_output=True, text=True, check=True).stdout
    stream = json.loads(out)["streams"][0]
    num, den = stream["avg_frame_rate"].split("/")
    return dict(width=int(stream["width"]), height=int(stream["height"]), fps=int(num) / int(den),
                frames=int(stream.get("nb_frames", 0)))


def letterbox_filter(src_w: int, src_h: int, width: int, height: int) -> str:
    scale = min(width / src_w, height / src_h)
    w, h = round(src_w * scale), round(src_h * scale)
    return (f"scale={w}:{h}:flags=area,"
            f"pad={width}:{height}:{(width - w) // 2}:{(height - h) // 2}:color=0x{PAD_GRAY:02x}{PAD_GRAY:02x}{PAD_GRAY:02x}")


def video_frames(video: Path, width: int, height: int, start_s: float = 0.0, duration_s: float | None = None):
    """Yield (frame index in the video, uint8 [3, height, width] RGB) for every frame from start_s on."""
    info = probe(video)
    first = round(start_s * info["fps"])
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start_s}", "-i", str(video)]
    if duration_s is not None:
        cmd += ["-t", f"{duration_s}"]
    cmd += ["-vf", letterbox_filter(info["width"], info["height"], width, height), "-pix_fmt", "rgb24",
            "-f", "rawvideo", "-"]
    size = width * height * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as ffmpeg:
        index = first
        while True:
            data = ffmpeg.stdout.read(size)
            if len(data) < size:
                break
            yield index, np.ascontiguousarray(np.frombuffer(data, np.uint8).reshape(height, width, 3).transpose(2, 0, 1))
            index += 1
    if ffmpeg.returncode not in (0, None):
        raise RuntimeError(f"ffmpeg failed on {video}")


def to_model_input(frame_u8: np.ndarray) -> np.ndarray:
    """uint8 [3, H, W] -> f32 [3, H, W] in [0, 1]."""
    return frame_u8.astype(np.float32) / np.float32(255.0)


def to_csv_field(frame_u8: np.ndarray) -> str:
    """The frame as the query's source field: base64 of the f32 tensor bytes (decoded by FROM_BASE64)."""
    return base64.b64encode(to_model_input(frame_u8).tobytes()).decode("ascii")
