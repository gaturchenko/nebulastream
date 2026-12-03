#!/usr/bin/env python3
"""Capacity of the fan-out query per precision configuration and number of worker threads (precision knob, step 5).

Does the cost model built from one-thread measurements predict what the engine sustains with several worker threads?
A query reads a file source as fast as it can, so frames / execution time is its capacity (frames per second); the
prediction is threads / cost per frame, with the cost per frame from the one-thread precision sweep
(precision_sweep/results.csv): the baseline (stage 1 + UNNEST + CROP_RESIZE) plus k times stage 2's cost per crop,
minus stage 1's int8 saving where stage 1 runs in int8.

The stream has a constant fan-out k (fanout_generator.py from the pool). Configurations, stage 1 / stage 2:
  fp32/fp32  detect fp32, DeiT-tiny fp32 at b
  fp32/int8  detect fp32, DeiT-tiny int8 at b
  int8/int8  detect int8 (calibrated on all four videos), DeiT-tiny int8 at b
systest only times queries that pass, so every sink emits one timestamp per vehicle and the expected rows come from the
generator log for fp32 stage 1, and from the engine's runtime (engine_runtime.py, which reproduces the engine's int8
counts) for int8 stage 1, which finds other vehicles.

Steps (DATA is the fan-out data directory):
  python capacity_test.py prepare DATA --k 8 --frames 120
  python capacity_test.py run DATA --threads 1 2 4 8 --rounds 2
  python capacity_test.py summarize DATA
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # frames.py, engine_runtime.py, also under python -I
from frames import STAGE1_HEIGHT, STAGE1_MODEL, STAGE1_WIDTH, to_model_input

CLASSES, CONF = [2, 3, 5, 7], 0.25
STAGE1_INT8 = STAGE1_MODEL.removesuffix(".onnx") + "_int8_mixed.onnx"
STAGE2 = {"fp32": "model/deit_tiny_vehicle5.onnx", "int8": "model/deit_tiny_vehicle5_int8.onnx"}
CONFIGS = [("fp32", "fp32"), ("fp32", "int8"), ("int8", "int8")]

HEADER = """\
# name: capacity_k{k}.test
# description: Capacity of the fan-out query at constant fan-out {k}, {frames} frames, per precision configuration
#              (capacity_test.py). Rows are one timestamp per vehicle.
# groups: [AdaptiveBaseline]

CREATE LOGICAL SOURCE camera(timestamp UINT64 NOT NULL, frameBase64 VARSIZED NOT NULL);
CREATE PHYSICAL SOURCE FOR camera TYPE File;
ATTACH FILE capacity/{stream}

CREATE MODEL detect_fp32 ('{stage1}') INPUT (frame VARSIZED) OUTPUT (detections VARSIZED) SET (1 AS INFERENCE.BATCH_SIZE);
CREATE MODEL detect_int8 ('{stage1_int8}') INPUT (frame VARSIZED) OUTPUT (detections VARSIZED) SET (1 AS INFERENCE.BATCH_SIZE);
CREATE MODEL classify_fp32 ('{stage2_fp32}') INPUT (crop VARSIZED) OUTPUT (label FLOAT32, prob FLOAT32) SET ({b} AS INFERENCE.BATCH_SIZE);
CREATE MODEL classify_int8 ('{stage2_int8}') INPUT (crop VARSIZED) OUTPUT (label FLOAT32, prob FLOAT32) SET ({b} AS INFERENCE.BATCH_SIZE);

CREATE SINK objects(TIMESTAMP UINT64 NOT NULL) TYPE File;
"""

QUERY = """
# stage 1 {p1}, stage 2 {p2}
SELECT timestamp FROM MODEL_INFERENCE(classify_{p2},
    (SELECT timestamp,
            CROP_RESIZE(frame, UINT32(3), UINT32({h}), UINT32({w}), x1, y1, x2, y2, UINT32(224), UINT32(224)) AS crop
     FROM UNNEST(detections, (x1 FLOAT32, y1 FLOAT32, x2 FLOAT32, y2 FLOAT32, conf FLOAT32, cls FLOAT32),
         MODEL_INFERENCE(detect_{p1}, (SELECT timestamp, FROM_BASE64(frameBase64) AS frame FROM camera)))
     WHERE conf > FLOAT32({conf:g}) AND ({classes})))
WHERE prob >= FLOAT32(0)
INTO objects;
----
"""

TOPOLOGY = """\
# One worker with {t} worker threads (capacity_test.py). The default 256 MiB budget is too small from 4 threads on:
# a frame is ~3 MB decoded plus k crops of 0.6 MB each in unpooled memory, and more threads keep more frames in flight.
workers:
  - host: "localhost:8080"
    data_address: "localhost:9090"
    max_operators: 10000
    config:
      worker:
        total_memory_in_bytes: 4294967296 # 4 GiB, half of it unpooled
        unpooled_memory_fraction: 0.5
        query_engine:
          number_of_worker_threads: {t}

allow_source_placement:
  - "localhost:8080"

allow_sink_placement:
  - "localhost:8080"
"""


def out_dir(data: Path) -> Path:
    return data / "capacity"


def prepare(args) -> None:
    from engine_runtime import EngineModel

    out = out_dir(args.data)
    out.mkdir(exist_ok=True)
    schedule = out / f"const_k{args.k}.json"
    schedule.write_text(json.dumps({"fps": 10, "seed": 2, "filter": {"classes": CLASSES, "conf": CONF},
                                    "phases": [{"duration_s": args.frames / 10, "dist": "const", "k": args.k}]}))
    stream, log = out / f"stream_k{args.k}.csv", out / f"log_k{args.k}.csv"
    subprocess.run([sys.executable, "-I", str(HERE / "fanout_generator.py"), str(args.data / "pool"), str(schedule),
                    "--log", str(log), "--csv", str(stream)], check=True, stdout=subprocess.DEVNULL)
    with open(log, newline="") as f:
        entries = list(csv.DictReader(f))
    assert all(int(e["count"]) == args.k for e in entries), "the pool cannot supply this fan-out for every frame"

    # int8 stage 1 finds other vehicles: count them as the engine does.
    meta = json.loads((args.data / "pool/meta.json").read_text())
    frames = np.memmap(args.data / "pool/frames.u8", np.uint8, "r", shape=(meta["n"], 3, meta["height"], meta["width"]))
    int8 = EngineModel(args.data / STAGE1_INT8)
    counts_int8 = []
    for e in entries:
        d = int8(to_model_input(frames[int(e["pool_id"])])[None])[0]
        counts_int8.append(int(((d[:, 4] > CONF) & np.isin(d[:, 5], CLASSES)).sum()))

    text = HEADER.format(k=args.k, frames=len(entries), stream=stream.name, stage1=STAGE1_MODEL, stage1_int8=STAGE1_INT8,
                         stage2_fp32=STAGE2["fp32"], stage2_int8=STAGE2["int8"], b=args.b)
    for p1, p2 in CONFIGS:
        counts = counts_int8 if p1 == "int8" else [args.k] * len(entries)
        text += QUERY.format(p1=p1, p2=p2, h=STAGE1_HEIGHT, w=STAGE1_WIDTH, conf=CONF,
                             classes=" OR ".join(f"cls = FLOAT32({c})" for c in CLASSES))
        text += "".join(f"{e['timestamp_ms']}\n" * c for e, c in zip(entries, counts))
    (out / f"capacity_k{args.k}.test").write_text(text)
    plan = dict(k=args.k, frames=len(entries), b=args.b, configs=CONFIGS, k_int8=float(np.mean(counts_int8)))
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    print(f"{len(entries)} frames at k={args.k}; int8 stage 1 finds {np.mean(counts_int8):.2f} vehicles per frame")


def run(args) -> None:
    out = out_dir(args.data)
    plan = json.loads((out / "plan.json").read_text())
    repo = HERE.parents[3]
    uid = subprocess.run(["id", "-u"], capture_output=True, text=True).stdout.strip()
    gid = subprocess.run(["id", "-g"], capture_output=True, text=True).stdout.strip()
    for t in args.threads:
        topology = out / f"topology_{t}.yaml"
        topology.write_text(TOPOLOGY.format(t=t))
        wd = out / f"wd_t{t}"
        subprocess.run(["rm", "-rf", str(wd)], check=True)
        wd.mkdir()
        cmd = ["docker", "run", "--rm", "-u", f"{uid}:{gid}", "-v", f"{repo}:/tmp/nebulastream", "-v",
               f"{args.data}:{args.data}", "-w", "/tmp/nebulastream", "nebulastream/nes-development:local",
               f"{args.build}/nes-systests/systest/systest", "-t", str(out / f"capacity_k{plan['k']}.test"),
               "--data", str(args.data), "--workingDir", str(wd), "--clusterConfig", str(topology), "--sequential",
               "-b", "--benchmark-rounds", str(args.rounds), "--query-timeout", "1800"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        (wd / "systest_stdout.txt").write_text(result.stdout + result.stderr)
        failed = [line for line in result.stdout.splitlines() if "FAIL" in line and "failed" not in line]
        print(f"threads={t}: exit {result.returncode}, {len(failed)} failed", flush=True)
        for line in failed[:3]:
            print("   ", line.strip()[:160])


def one_thread_cost(data: Path, k: int, b: int, k_int8: float) -> dict:
    """Seconds per frame on one thread, from the precision sweep at the same k."""
    rows = list(csv.DictReader(open(data / "precision_sweep/results.csv")))
    pick = lambda **kv: next(r for r in rows if all(r[a] == str(v) for a, v in kv.items()))
    base = float(pick(k=k, kind="baseline")["time_s"]) / int(pick(k=k, kind="baseline")["frames"])
    stage1_saving = (float(pick(k=k, kind="stage1", model="yolo_fp32")["ms_per_frame"])
                     - float(pick(k=k, kind="stage1", model="yolo_int8")["ms_per_frame"])) / 1000
    crop = {"fp32": float(pick(k=k, kind="stage2", model="tiny", b=b)["stage2_ms_per_crop"]) / 1000,
            "int8": float(pick(k=k, kind="stage2", model="tiny_int8", b=b)["stage2_ms_per_crop"]) / 1000}
    return {("fp32", "fp32"): base + k * crop["fp32"], ("fp32", "int8"): base + k * crop["int8"],
            ("int8", "int8"): base - stage1_saving + k_int8 * crop["int8"]}


def summarize(args) -> None:
    out = out_dir(args.data)
    plan = json.loads((out / "plan.json").read_text())
    cost = one_thread_cost(args.data, plan["k"], plan["b"], plan["k_int8"])
    rows = []
    for wd in sorted(out.glob("wd_t*"), key=lambda p: int(p.name[4:])):
        t = int(wd.name[4:])
        reports = list(wd.rglob("BenchmarkResults.json"))
        if not reports:
            continue
        times = {int(r["query name"].rsplit(":", 1)[1]): r["time"] for r in json.loads(reports[0].read_text())}
        for i, config in enumerate(map(tuple, plan["configs"]), start=1):
            if i not in times:
                continue
            measured = plan["frames"] / times[i]
            predicted = t / cost[config]
            rows.append(dict(threads=t, stage1=config[0], stage2=config[1], time_s=times[i], fps=measured,
                             predicted_fps=predicted, ratio=measured / predicted))
    with open(out / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"one-thread cost per frame: " + ", ".join(f"{a}/{b} {1000 * c:.0f} ms" for (a, b), c in cost.items()))
    print(f"{'threads':>7} {'config':>10} {'frames/s':>9} {'predicted':>10} {'ratio':>6}")
    for r in rows:
        print(f"{r['threads']:>7} {r['stage1'] + '/' + r['stage2']:>10} {r['fps']:9.2f} {r['predicted_fps']:10.2f} "
              f"{r['ratio']:6.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("data", type=Path)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--b", type=int, default=4)
    r = commands.add_parser("run")
    r.add_argument("data", type=Path)
    r.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8])
    r.add_argument("--rounds", type=int, default=2)
    r.add_argument("--build", default="cmake-build-release-docker")
    s = commands.add_parser("summarize")
    s.add_argument("data", type=Path)
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "summarize": summarize}[args.command](args)


if __name__ == "__main__":
    main()
