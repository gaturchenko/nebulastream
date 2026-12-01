#!/usr/bin/env python3
"""Generate a camera stream with a controlled stage-1 fan-out from the count-indexed frame pool.

Each frame slot gets a target fan-out (number of stage-1 detections that pass the query's class
and confidence filter) from a schedule, and the generator sends a real pool frame with exactly
that count. Stage 1 therefore runs on real frames at real cost while the fan-out into the
per-object stage follows the experiment's parameters.

Schedule (JSON):
  {
    "fps": 10, "seed": 1, "start_timestamp_ms": 0,
    "filter": {"classes": [2, 3, 5, 7], "conf": 0.25},
    "phases": [
      {"duration_s": 30, "dist": "const",   "k": 3},
      {"duration_s": 30, "dist": "poisson", "mean": 2},
      {"duration_s": 30, "dist": "uniform", "low": 0, "high": 8},
      {"duration_s": 30, "dist": "bimodal", "low": 0, "high": 8, "p_high": 0.5},
      {"duration_s": 30, "dist": "poisson", "mean": {"ramp": [1, 10]}},
      {"duration_s": 60, "dist": "poisson", "mean": {"sin": {"mean": 4, "amplitude": 3, "period_s": 20}}},
      {"dist": "recorded", "camera": "bellevue_ne8th", "start_s": 95, "duration_s": 40}
    ]
  }
A numeric parameter is a constant, {"ramp": [from, to]} (linear over the phase) or
{"sin": {"mean", "amplitude", "period_s"}}. A fractional const k is rounded stochastically, so its
mean holds. "recorded" replays a camera's frames in their original order (optionally from video
second "start_s" for "duration_s"), i.e. the real fan-out trace. At a schedule fps below the
video's (pool meta "fps"), it takes every round(video fps / fps)-th frame, so the replay covers
real time. A target the pool cannot meet is clamped to the nearest available count, and the clamp
is logged and counted in the summary.

Within a count, frames are drawn in a shuffled cycle, so repeats only happen after every frame of
that count has been used. Event timestamps are start_timestamp_ms + i * 1000 / fps.

Outputs (any combination):
  --log LOG.csv     one row per frame: i, timestamp_ms, phase, target, count, pool_id, clamped
  --csv OUT.csv     the stream as the query's source file: timestamp,base64(f32 frame)
  --serve PORT      the stream over TCP to a NES TCP source, paced at fps
Without --csv or --serve it only plans the sequence and prints the summary.

Usage: python fanout_generator.py POOL_DIR SCHEDULE.json [--log L.csv] [--csv O.csv | --serve 9100]
                                  [--classes 2 3 5 7] [--conf 0.25] [--cameras bellevue_ne8th ...]
"""

import argparse
import csv
import json
import math
import socket
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # frames.py, also under python -I
from frames import to_csv_field

VEHICLES = [2, 3, 5, 7]  # COCO car, motorcycle, bus, truck


class Pool:
    def __init__(self, directory: Path, classes, conf: float, cameras=None):
        meta = json.loads((directory / "meta.json").read_text())
        self.height, self.width, self.k, n = meta["height"], meta["width"], meta["k"], meta["n"]
        self.fps = float(meta.get("fps", 10))
        self.frames = np.memmap(directory / "frames.u8", np.uint8, "r", shape=(n, 3, self.height, self.width))
        detections = np.load(directory / "detections.npy")
        with open(directory / "frames.csv", newline="") as f:
            self.info = list(csv.DictReader(f))
        passes = (detections[..., 4] > conf) & np.isin(detections[..., 5], classes)
        self.counts = passes.sum(axis=1)
        self.usable = np.array([cameras is None or row["camera"] in cameras for row in self.info])
        self.buckets = {}
        for i in np.flatnonzero(self.usable):
            self.buckets.setdefault(int(self.counts[i]), []).append(int(i))

    def recorded(self, camera: str, start_s: float, stride: int):
        """The camera's frames in video order from video second start_s, every stride-th one."""
        ids = [i for i, row in enumerate(self.info) if row["camera"] == camera]
        if not ids:
            raise SystemExit(f"no pool frames for camera {camera!r}")
        ids = sorted(ids, key=lambda i: int(self.info[i]["position"]))
        first = round(start_s * self.fps)
        return [i for i in ids if int(self.info[i]["position"]) >= first][::stride]


class Picker:
    """Shuffled cycle per count, so a frame repeats only after its whole count bucket was used."""

    def __init__(self, pool: Pool, rng: np.random.Generator):
        self.pool, self.rng = pool, rng
        self.available = sorted(pool.buckets)
        self.order, self.cursor = {}, {}

    def pick(self, target: int):
        count = target
        if count not in self.pool.buckets:
            count = min(self.available, key=lambda c: (abs(c - target), c))
        if self.cursor.get(count, 0) == 0:
            self.order[count] = self.rng.permutation(self.pool.buckets[count])
        frame = int(self.order[count][self.cursor.get(count, 0)])
        self.cursor[count] = (self.cursor.get(count, 0) + 1) % len(self.order[count])
        return frame, count, count != target


def value(spec, progress: float, t: float) -> float:
    if isinstance(spec, (int, float)):
        return float(spec)
    if "ramp" in spec:
        start, end = spec["ramp"]
        return start + (end - start) * progress
    if "sin" in spec:
        s = spec["sin"]
        return s["mean"] + s["amplitude"] * math.sin(2 * math.pi * t / s["period_s"])
    raise ValueError(f"unknown parameter {spec!r}")


def draw(phase: dict, progress: float, t: float, rng: np.random.Generator) -> int:
    dist = phase["dist"]
    p = lambda name: value(phase[name], progress, t)
    if dist == "const":
        k = max(p("k"), 0.0)
        return int(math.floor(k) + (rng.random() < k - math.floor(k)))
    if dist == "poisson":
        return int(rng.poisson(max(p("mean"), 0.0)))
    if dist == "uniform":
        return int(rng.integers(round(p("low")), round(p("high")) + 1))
    if dist == "bimodal":
        return int(round(p("high")) if rng.random() < p("p_high") else round(p("low")))
    raise ValueError(f"unknown distribution {dist!r}")


def plan(pool: Pool, schedule: dict):
    fps = float(schedule.get("fps", 10))
    rng = np.random.default_rng(schedule.get("seed", 0))
    picker = Picker(pool, rng)
    start_ms = int(schedule.get("start_timestamp_ms", 0))
    sequence = []
    for index, phase in enumerate(schedule["phases"]):
        if phase["dist"] == "recorded":
            stride = max(1, round(pool.fps / fps))
            ids = pool.recorded(phase["camera"], float(phase.get("start_s", 0)), stride)
            if "duration_s" in phase:
                ids = ids[: round(phase["duration_s"] * fps)]
            for frame in ids:
                count = int(pool.counts[frame])
                sequence.append((index, count, count, frame, False))
            continue
        slots = round(phase["duration_s"] * fps)
        for j in range(slots):
            target = draw(phase, j / max(slots - 1, 1), j / fps, rng)
            frame, count, clamped = picker.pick(target)
            sequence.append((index, target, count, frame, clamped))
    return [(i, start_ms + round(i * 1000 / fps), *s) for i, s in enumerate(sequence)], fps


def summarize(pool: Pool, schedule: dict, sequence) -> None:
    support = {c: len(ids) for c, ids in sorted(pool.buckets.items())}
    print(f"pool: {int(pool.usable.sum())} usable frames; frames per fan-out: {support}")
    for index, phase in enumerate(schedule["phases"]):
        rows = [s for s in sequence if s[2] == index]
        if not rows:
            continue
        target = np.array([r[3] for r in rows])
        count = np.array([r[4] for r in rows])
        clamped = sum(r[6] for r in rows)
        distinct = len({r[5] for r in rows})
        label = json.dumps({k: v for k, v in phase.items() if k != "duration_s"})
        print(f"phase {index} {label}: {len(rows)} frames, target mean {target.mean():.2f} var {target.var():.2f}, "
              f"fan-out mean {count.mean():.2f} var {count.var():.2f} max {count.max()}, "
              f"{clamped} clamped ({clamped / len(rows):.1%}), {distinct} distinct frames")
    total = sum(r[4] for r in sequence)
    print(f"total: {len(sequence)} frames, {total} stage-2 objects")


def serve(pool: Pool, sequence, fps: float, port: int, accept_timeout: float) -> None:
    with socket.create_server(("0.0.0.0", port)) as server:
        server.settimeout(accept_timeout)
        print(f"waiting for the TCP source on port {port}", flush=True)
        try:
            connection, peer = server.accept()
        except socket.timeout:
            raise SystemExit(f"no TCP source connected within {accept_timeout:g} s")
    with connection:
        connection.settimeout(None)
        print(f"connected to {peer[0]}:{peer[1]}, sending {len(sequence)} frames at {fps:g} FPS", flush=True)
        period, start, late = 1.0 / fps, time.monotonic(), 0
        for n, row in enumerate(sequence):
            line = f"{row[1]},{to_csv_field(pool.frames[row[5]])}\n".encode("ascii")
            delay = start + n * period - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            elif delay < -period:
                late += 1
            connection.sendall(line)
        connection.shutdown(socket.SHUT_WR)
    elapsed = time.monotonic() - start
    print(f"sent {len(sequence)} frames in {elapsed:.1f} s ({len(sequence) / elapsed:.2f} FPS), "
          f"{late} more than one period late")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pool", type=Path)
    parser.add_argument("schedule", type=Path)
    parser.add_argument("--classes", type=int, nargs="+", help="override the schedule's filter classes")
    parser.add_argument("--conf", type=float, help="override the schedule's filter confidence")
    parser.add_argument("--cameras", nargs="+", help="draw only from these cameras (frames.csv camera column)")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--serve", type=int, metavar="PORT")
    parser.add_argument("--accept-timeout", type=float, default=300.0)
    args = parser.parse_args()

    schedule = json.loads(args.schedule.read_text())
    flt = schedule.get("filter", {})
    classes = args.classes or flt.get("classes", VEHICLES)
    conf = args.conf if args.conf is not None else flt.get("conf", 0.25)
    pool = Pool(args.pool, classes, conf, set(args.cameras) if args.cameras else None)
    sequence, fps = plan(pool, schedule)
    summarize(pool, schedule, sequence)

    if args.log:
        with open(args.log, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["i", "timestamp_ms", "phase", "target", "count", "pool_id", "clamped"])
            writer.writerows([*row[:6], int(row[6])] for row in sequence)
    if args.csv:
        with open(args.csv, "w") as f:
            for row in sequence:
                f.write(f"{row[1]},{to_csv_field(pool.frames[row[5]])}\n")
        print(f"wrote {args.csv}")
    if args.serve is not None:
        serve(pool, sequence, fps, args.serve, args.accept_timeout)


if __name__ == "__main__":
    sys.exit(main())
