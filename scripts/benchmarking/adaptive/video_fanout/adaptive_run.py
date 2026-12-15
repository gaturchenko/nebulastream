#!/usr/bin/env python3
"""A test run of the worker's adaptive controller on the fan-out query (batch size and fp32/int8 of stage 2).

The generator serves a paced stream over TCP whose fan-out changes by phase, so the stage-2 load moves between
underload and overload at a constant frame rate. DeiT-tiny (vehicle5) declares its int8 variant, its confidence field
and a confidence budget; stage 1 (YOLO26n) has no FLOAT32 confidence field, so it stays fp32 and unbatched.
The sink emits one timestamp per vehicle, so the expected rows come from the generator log (stage 1 is always fp32).

Steps (DATA is the fan-out data directory, BUILD a release build directory):
  python -I adaptive_run.py prepare DATA --fps 5 --phases 60:2 90:16 60:2
  python -I adaptive_run.py run DATA --build cmake-build-release --threads 4
  python -I adaptive_run.py summarize DATA
The worker writes its statistics and the controller's decisions to DATA/adaptive_run/stats_*.csv.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from frames import STAGE1_HEIGHT, STAGE1_MODEL, STAGE1_WIDTH

CLASSES, CONF, PORT = [2, 3, 5, 7], 0.25, 9100

TEST = """\
# name: adaptive_run.test
# description: Test run of the adaptive controller on the fan-out query (adaptive_run.py). The stream comes over TCP
#              from fanout_generator.py at {fps:g} FPS with phases {phases}. Stage 2 may switch its batch size
#              (candidates up to {b}) and to its int8 variant. Rows are one timestamp per vehicle.
# groups: [AdaptiveBaseline]

CREATE LOGICAL SOURCE camera(timestamp UINT64 NOT NULL, frameBase64 VARSIZED NOT NULL);
CREATE PHYSICAL SOURCE FOR camera TYPE TCP SET(
  'localhost:8080' AS "SOURCE"."HOST",
  'localhost' AS TCP_SOURCE.SOCKET_HOST,
  {port} AS TCP_SOURCE.SOCKET_PORT,
  100 AS TCP_SOURCE.FLUSH_INTERVAL_MS,
  60000 AS TCP_SOURCE.CONNECT_TIMEOUT_MS,
  'CSV' AS INPUT_FORMATTER."TYPE",
  '\\n' AS CSV_INPUT_FORMATTER.TUPLE_DELIMITER,
  ',' AS CSV_INPUT_FORMATTER.FIELD_DELIMITER
);

CREATE MODEL detect ('{stage1}') INPUT (frame VARSIZED) OUTPUT (detections VARSIZED) SET (1 AS INFERENCE.BATCH_SIZE);
CREATE MODEL classify_int8 ('model/deit_tiny_vehicle5_int8.onnx') INPUT (crop VARSIZED) OUTPUT (label FLOAT32, prob FLOAT32);
CREATE MODEL classify ('model/deit_tiny_vehicle5.onnx') INPUT (crop VARSIZED) OUTPUT (label FLOAT32, prob FLOAT32)
SET ({b} AS INFERENCE.BATCH_SIZE, 'prob' AS INFERENCE.CONFIDENCE, 'classify_int8' AS INFERENCE.INT8_VARIANT,
     {drop:g} AS INFERENCE.MAX_CONFIDENCE_DROP);

CREATE SINK objects(TIMESTAMP UINT64 NOT NULL) TYPE File;

SELECT timestamp FROM MODEL_INFERENCE(classify,
    (SELECT timestamp,
            CROP_RESIZE(frame, UINT32(3), UINT32({h}), UINT32({w}), x1, y1, x2, y2, UINT32(224), UINT32(224)) AS crop
     FROM UNNEST(detections, (x1 FLOAT32, y1 FLOAT32, x2 FLOAT32, y2 FLOAT32, conf FLOAT32, cls FLOAT32),
         MODEL_INFERENCE(detect, (SELECT timestamp, FROM_BASE64(frameBase64) AS frame FROM camera)))
     WHERE conf > FLOAT32({conf:g}) AND ({classes})))
WHERE prob >= FLOAT32(0)
INTO objects;
----
"""

TOPOLOGY = """\
# One worker with {t} worker threads (adaptive_run.py), 4 GiB as in capacity_test.py.
workers:
  - host: "localhost:8080"
    data_address: "localhost:9090"
    max_operators: 10000
    config:
      worker:
        total_memory_in_bytes: 4294967296
        unpooled_memory_fraction: 0.5
        query_engine:
          number_of_worker_threads: {t}

allow_source_placement:
  - "localhost:8080"

allow_sink_placement:
  - "localhost:8080"
"""


def out_dir(data: Path) -> Path:
    return data / "adaptive_run"


def generator(data: Path, *extra: str) -> list[str]:
    out = out_dir(data)
    return [sys.executable, "-I", str(HERE / "fanout_generator.py"), str(data / "pool"), str(out / "schedule.json"),
            "--log", str(out / "log.csv"), *extra]


def prepare(args) -> None:
    out = out_dir(args.data)
    out.mkdir(exist_ok=True)
    phases = [dict(zip(("duration_s", "k"), map(float, p.split(":")))) for p in args.phases]
    schedule = {"fps": args.fps, "seed": 3, "filter": {"classes": CLASSES, "conf": CONF},
                "phases": [{"duration_s": p["duration_s"], "dist": "const", "k": p["k"]} for p in phases]}
    (out / "schedule.json").write_text(json.dumps(schedule, indent=1))
    subprocess.run(generator(args.data), check=True)
    with open(out / "log.csv", newline="") as f:
        entries = list(csv.DictReader(f))
    text = TEST.format(fps=args.fps, phases=" ".join(args.phases), b=args.b, port=PORT, stage1=STAGE1_MODEL,
                       drop=args.drop, h=STAGE1_HEIGHT, w=STAGE1_WIDTH, conf=CONF,
                       classes=" OR ".join(f"cls = FLOAT32({c})" for c in CLASSES))
    text += "".join(f"{e['timestamp_ms']}\n" * int(e["count"]) for e in entries)
    (out / "adaptive_run.test").write_text(text)
    print(f"{len(entries)} frames, {sum(int(e['count']) for e in entries)} vehicles")


def run(args) -> None:
    out = out_dir(args.data)
    repo = HERE.parents[3]
    topology = out / f"topology_{args.threads}.yaml"
    topology.write_text(TOPOLOGY.format(t=args.threads))
    wd = out / "wd"
    subprocess.run(["rm", "-rf", str(wd)], check=True)
    wd.mkdir()
    for old in out.glob("stats_*.csv"):
        old.unlink()
    planned = (out / "log.csv").read_bytes()

    with open(out / "generator.txt", "w") as gen_log:
        gen = subprocess.Popen(generator(args.data, "--serve", str(PORT), "--accept-timeout", "600"), stdout=gen_log,
                               stderr=subprocess.STDOUT)
    time.sleep(3)  # the generator loads the pool and listens before the source connects
    env = dict(os.environ, PATH=f"{args.ovc_bin}:{os.environ['PATH']}")
    worker_flags = ["--adaptive_controller=true", f"--runtime_statistics_output={out / 'stats'}",
                    f"--adaptive_controller_interval_ms={args.interval_ms}"]
    if args.cycle_ms:
        worker_flags += [f"--adaptive_controller_cycle_ms={args.cycle_ms}", "--adaptive_controller_cycle_int8=true"]
    cmd = [str(repo / args.build / "nes-systests/systest/systest"), "-t", str(out / "adaptive_run.test"),
           "--data", str(args.data), "--workingDir", str(wd), "--clusterConfig", str(topology), "--sequential",
           "--query-timeout", "3600", "--", *worker_flags]
    print(" ".join(cmd), flush=True)
    started = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=repo)
    (out / "systest_stdout.txt").write_text(result.stdout + result.stderr)
    try:
        gen.wait(timeout=30)
    except subprocess.TimeoutExpired:
        gen.kill()
    print(f"systest exit {result.returncode} after {time.time() - started:.0f} s; generator exit {gen.returncode}")
    print((out / "generator.txt").read_text().strip().splitlines()[-1])
    if (out / "log.csv").read_bytes() != planned:
        print("WARNING: the served sequence differs from the prepared one")
    for line in result.stdout.splitlines():
        if "PASSED" in line or "FAILED" in line or "failed" in line:
            print("   ", line.strip()[:200])


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def summarize(args) -> None:
    out = out_dir(args.data)
    worker = read(out / "stats_worker.csv")
    # Stage 2 is the operator with a confidence field (systest prefixes the model names).
    inference = [r for r in read(out / "stats_inference.csv") if r["confidence_field"]]
    latency = read(out / "stats_latency.csv")
    decisions = read(out / "stats_controller.csv")
    switches = read(out / "stats_switches.csv")
    if not worker:
        raise SystemExit("no statistics found")
    t0 = int(worker[0]["time_ms"])
    rel = lambda r: (int(r["time_ms"]) - t0) / 1000

    print("decisions:")
    for d in decisions:
        print(f"  t={rel(d):6.1f}s b{d['from_batch_size']}{' int8' if d['from_int8'] == '1' else ''} -> "
              f"b{d['to_batch_size']}{' int8' if d['to_int8'] == '1' else ''} accepted={d['accepted']} "
              f"util={d['utilization']} blocked={float(d['max_blocked']):.3f} mean_batch={d['mean_batch']} "
              f"conf={d['mean_confidence']} base={d['baseline']} ({d['reason']})")
    print("switch events:")
    for s in switches:
        rss = lambda v: f"{int(v) / 2**20:.0f}" if int(v) >= 0 else "-"
        print(f"  t={rel(s):6.1f}s {s['event']:8} b{s['from_batch_size']}/{s['from_int8']} -> "
              f"b{s['to_batch_size']}/{s['to_int8']} runtimes={s['runtimes']} {s['duration_ms']} ms "
              f"rss {rss(s['rss_before_bytes'])} -> {rss(s['rss_after_bytes'])} MiB")

    # A timeline at the sampler's resolution, every `step` seconds.
    rows, last = [], {}
    series = [(rel(r), "w", r) for r in worker] + [(rel(r), "i", r) for r in inference] + \
             [(rel(r), "l", r) for r in latency]
    series.sort(key=lambda x: x[0])
    next_t = 0.0
    for t, kind, r in series:
        last[kind] = r
        if t >= next_t and "w" in last:
            w, i, l = last.get("w", {}), last.get("i", {}), last.get("l", {})
            rows.append(dict(t_s=round(t, 1), utilization=w.get("utilization", ""), rss_mib=round(int(w["rss_bytes"]) / 2**20),
                             batch_size=i.get("active_batch_size", ""), int8=i.get("active_int8", ""),
                             mean_batch=i.get("mean_batch", ""), records_per_s=i.get("records_per_s", ""),
                             conf_mean=i.get("conf_mean", ""), latency_p50_ms=l.get("p50_ms", ""),
                             latency_p95_ms=l.get("p95_ms", ""), watermark_lag_ms=l.get("watermark_lag_ms", "")))
            next_t = t + args.step
    with open(out / "timeline.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"timeline ({len(rows)} rows) in {out / 'timeline.csv'}")
    for r in rows:
        print("  " + " ".join(f"{k}={v}" for k, v in r.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("data", type=Path)
    p.add_argument("--fps", type=float, default=5)
    p.add_argument("--phases", nargs="+", default=["60:2", "90:16", "60:2"], help="duration_s:k of each phase")
    p.add_argument("--b", type=int, default=8)
    p.add_argument("--drop", type=float, default=0.05)
    r = commands.add_parser("run")
    r.add_argument("data", type=Path)
    r.add_argument("--build", default="cmake-build-release")
    r.add_argument("--threads", type=int, default=4)
    r.add_argument("--interval-ms", type=int, default=500)
    r.add_argument("--cycle-ms", type=int, default=0, help="test mode: cycle through all settings instead of the policy")
    r.add_argument("--ovc-bin", default=str(Path.home() / "venvs/adaptive/bin"))
    s = commands.add_parser("summarize")
    s.add_argument("data", type=Path)
    s.add_argument("--step", type=float, default=5.0)
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "summarize": summarize}[args.command](args)


if __name__ == "__main__":
    main()
