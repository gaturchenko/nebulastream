#!/usr/bin/env python3
"""Stage-2 cost sweep of the fan-out query: constant fan-out k x stage-2 batch size b x stage-2 model.

Every query runs on one worker with one worker thread (topology single-node-1thread.yaml), so the pipelines of a query
run one after another and its time is the sum of its stages. Each fan-out level gets one test file with
  - a baseline: stage 1 + UNNEST + filter + CROP_RESIZE, without stage 2;
  - the full query for every (model, b), with stage 1 pinned to batch size 1;
  - with --stage1 fp32 int8, a stage-1-only query per precision (stage 1 and FROM_BASE64, one row per frame), whose
    rows do not depend on what stage 1 detects, so stage 1 in int8 can be timed although it finds other vehicles.
Models (--models) include the int8 variants (quantize_models.py), e.g. --models tiny tiny_int8 small small_int8.
The stage-2 cost is the full query's time minus the baseline's. systest's benchmark mode (-b) measures each query's
execution and keeps the best of --rounds rounds. It only measures passing queries, so the sinks emit one row per
detection (timestamp only) and the expected rows follow from the generator log; correctness of the labels themselves
is checked separately by check_stage2.py.

Steps (DATA is the fan-out data directory, the systest --data directory):
  python sweep_stage2.py prepare DATA --ks 1 2 4 8 --frames 100        # streams + tests in DATA/sweep/
  python sweep_stage2.py run DATA --build cmake-build-release-docker --rounds 3
  python sweep_stage2.py summarize DATA                                # DATA/sweep/results.csv + table
All steps take --dir NAME (default sweep) for the sweep's directory under DATA.
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # frames.py, also under python -I
from frames import STAGE1_HEIGHT, STAGE1_MODEL, STAGE1_WIDTH

HERE = Path(__file__).resolve().parent
HEIGHT, WIDTH, SIZE = STAGE1_HEIGHT, STAGE1_WIDTH, 224
CLASSES, CONF = [2, 3, 5, 7], 0.25

HEADER = """\
# name: {name}
# description: Stage-2 cost sweep at constant fan-out {k}, {frames} frames (sweep_stage2.py). Rows are one timestamp per
#              detection; the labels are checked separately by check_stage2.py.
# groups: [AdaptiveBaseline]

CREATE LOGICAL SOURCE camera(timestamp UINT64 NOT NULL, frameBase64 VARSIZED NOT NULL);
CREATE PHYSICAL SOURCE FOR camera TYPE File;
ATTACH FILE {stream}

CREATE MODEL detect ('{stage1_model}')
INPUT (frame VARSIZED)
OUTPUT (detections VARSIZED)
SET (1 AS INFERENCE.BATCH_SIZE);
{stage1_int8}
CREATE SINK objects(TIMESTAMP UINT64 NOT NULL) TYPE File;
"""

MODEL = """
CREATE MODEL {name} ('{path}')
INPUT (crop VARSIZED)
OUTPUT (label FLOAT32, prob FLOAT32)
SET ({b} AS INFERENCE.BATCH_SIZE);
"""

CROPS = f"""SELECT timestamp,
            CROP_RESIZE(frame, UINT32(3), UINT32({HEIGHT}), UINT32({WIDTH}), x1, y1, x2, y2, UINT32({SIZE}), UINT32({SIZE})) AS crop
     FROM UNNEST(detections, (x1 FLOAT32, y1 FLOAT32, x2 FLOAT32, y2 FLOAT32, conf FLOAT32, cls FLOAT32),
         MODEL_INFERENCE(detect, (SELECT timestamp, FROM_BASE64(frameBase64) AS frame FROM camera)))
     WHERE conf > FLOAT32({CONF:g}) AND ({" OR ".join(f"cls = FLOAT32({c})" for c in CLASSES)})"""

# The baseline keeps the crop alive (its size is read) so that CROP_RESIZE is not optimized away.
BASELINE = f"""
# baseline: no stage 2
SELECT timestamp FROM ({CROPS}) WHERE CHAR_LENGTH(crop) > UINT32(0)
INTO objects;
----
"""

STAGE1_INT8 = """
CREATE MODEL detect_int8 ('{path}')
INPUT (frame VARSIZED)
OUTPUT (detections VARSIZED)
SET (1 AS INFERENCE.BATCH_SIZE);
"""

STAGE1_ONLY = """
# stage 1 only, {precision}
SELECT timestamp FROM MODEL_INFERENCE({name}, (SELECT timestamp, FROM_BASE64(frameBase64) AS frame FROM camera))
WHERE CHAR_LENGTH(detections) > UINT32(0)
INTO objects;
----
"""

FULL = """
# {model} b={b}
SELECT timestamp FROM MODEL_INFERENCE({name}, ({crops})) WHERE prob >= FLOAT32(0)
INTO objects;
----
"""

MODELS = {"tiny": "model/deit_tiny_vehicle5.onnx", "small": "model/deit_small_vehicle5.onnx",
          "tiny_int8": "model/deit_tiny_vehicle5_int8.onnx", "small_int8": "model/deit_small_vehicle5_int8.onnx",
          "tiny_imagenet": "model/deit_tiny_top1.onnx", "small_imagenet": "model/deit_small_top1.onnx"}


def int8_path(path: str) -> str:
    return path.removesuffix(".onnx") + "_int8.onnx"


def sweep_dir(args) -> Path:
    return args.data / args.dir


def prepare(args) -> None:
    out = sweep_dir(args)
    out.mkdir(exist_ok=True)
    plan = {"frames": args.frames, "ks": args.ks, "batches": args.batches, "models": args.models,
            "stage1": args.stage1, "tests": []}
    for k in args.ks:
        schedule = out / f"const_k{k}.json"
        schedule.write_text(json.dumps({
            "fps": 10, "seed": 1, "filter": {"classes": CLASSES, "conf": CONF},
            "phases": [{"duration_s": args.frames / 10, "dist": "const", "k": k}]}))
        stream, log = out / f"stream_k{k}.csv", out / f"log_k{k}.csv"
        if not stream.exists() or args.force:
            subprocess.run([sys.executable, "-I", str(HERE / "fanout_generator.py"), str(args.data / "pool"), str(schedule),
                            "--log", str(log), "--csv", str(stream)], check=True, stdout=subprocess.DEVNULL)
        with open(log, newline="") as f:
            entries = list(csv.DictReader(f))
        assert all(int(e["count"]) == k for e in entries), f"k={k}: the pool cannot supply this fan-out for every frame"
        expected = "".join(f"{e['timestamp_ms']}\n" * k for e in entries)

        queries = [{"kind": "baseline"}]
        text = HEADER.format(name=f"sweep_k{k}.test", k=k, frames=len(entries), stream=f"{args.dir}/{stream.name}",
                             stage1_model=STAGE1_MODEL,
                             stage1_int8=STAGE1_INT8.format(path=int8_path(STAGE1_MODEL)) if "int8" in args.stage1 else "")
        for model in args.models:
            for b in args.batches:
                text += MODEL.format(name=f"classify_{model}_b{b}", path=MODELS[model], b=b)
        text += BASELINE + expected
        for precision in args.stage1:
            name = "detect" if precision == "fp32" else "detect_int8"
            text += STAGE1_ONLY.format(precision=precision, name=name) + "".join(f"{e['timestamp_ms']}\n" for e in entries)
            queries.append({"kind": "stage1", "model": f"yolo_{precision}"})
        for model in args.models:
            for b in args.batches:
                text += FULL.format(model=model, b=b, name=f"classify_{model}_b{b}", crops=CROPS) + expected
                queries.append({"kind": "stage2", "model": model, "b": b})
        test = out / f"sweep_k{k}.test"
        test.write_text(text)
        plan["tests"].append({"k": k, "test": test.name, "frames": len(entries), "queries": queries})
        print(f"k={k}: {len(entries)} frames, {len(queries)} queries -> {test}")
    (out / "plan.json").write_text(json.dumps(plan, indent=1))


def run(args) -> None:
    out = sweep_dir(args)
    plan = json.loads((out / "plan.json").read_text())
    repo = HERE.parents[3]
    topology = HERE / "single-node-1thread.yaml"
    for entry in plan["tests"]:
        if args.only_k and entry["k"] not in args.only_k:
            continue
        wd = out / f"wd_k{entry['k']}"
        subprocess.run(["rm", "-rf", str(wd)], check=True)
        wd.mkdir()
        cmd = ["docker", "run", "--rm", "-u", f"{_id('-u')}:{_id('-g')}", "-v", f"{repo}:/tmp/nebulastream", "-v",
               f"{args.data}:{args.data}", "-w", "/tmp/nebulastream", "nebulastream/nes-development:local",
               f"{args.build}/nes-systests/systest/systest", "-t", str(out / entry["test"]), "--data", str(args.data),
               "--workingDir", str(wd), "--clusterConfig", f"/tmp/nebulastream/{topology.relative_to(repo)}",
               "--sequential", "-b", "--benchmark-rounds", str(args.rounds), "--query-timeout", "1200"]
        print(f"k={entry['k']}: {' '.join(cmd[-14:])}", flush=True)
        result = subprocess.run(cmd, capture_output=True, text=True)
        (wd / "systest_stdout.txt").write_text(result.stdout + result.stderr)
        failed = [line for line in result.stdout.splitlines() if "FAILED" in line]
        print(f"  exit {result.returncode}, {len(failed)} failed", flush=True)
        for line in failed[:5]:
            print("   ", line.strip()[:160])


def _id(flag: str) -> str:
    return subprocess.run(["id", flag], capture_output=True, text=True, check=True).stdout.strip()


def summarize(args) -> None:
    out = sweep_dir(args)
    plan = json.loads((out / "plan.json").read_text())
    rows = []
    for entry in plan["tests"]:
        reports = list((out / f"wd_k{entry['k']}").rglob("BenchmarkResults.json"))
        if not reports:
            print(f"k={entry['k']}: no BenchmarkResults.json")
            continue
        times = {}
        for row in json.loads(reports[0].read_text()):
            name = row["query name"]  # "<test name>:<query number>"
            times[int(name.rsplit(":", 1)[1])] = row["time"]
        crops = entry["frames"] * entry["k"]
        baseline = times.get(1)
        for i, query in enumerate(entry["queries"], start=1):
            t = times.get(i)
            row = {"k": entry["k"], "frames": entry["frames"], "crops": crops, "kind": query["kind"],
                   "model": query.get("model", ""), "b": query.get("b", ""), "time_s": t}
            if query["kind"] == "stage2" and t is not None and baseline is not None:
                row["stage2_s"] = t - baseline
                row["stage2_ms_per_crop"] = 1000 * (t - baseline) / crops if crops else None
            if query["kind"] in ("baseline", "stage1") and t is not None:
                row["ms_per_frame"] = 1000 * t / entry["frames"]
            rows.append(row)
    fields = ["k", "frames", "crops", "kind", "model", "b", "time_s", "ms_per_frame", "stage2_s", "stage2_ms_per_crop"]
    with open(out / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{out / 'results.csv'}\n")
    print(f"{'k':>3} {'model':>12} {'b':>3} {'time s':>8} {'stage2 s':>9} {'ms/crop':>8} {'vs b=1':>7}")
    for row in rows:
        if row["kind"] in ("baseline", "stage1"):
            label = "baseline" if row["kind"] == "baseline" else row["model"]
            print(f"{row['k']:>3} {label:>12} {'-':>3} {row['time_s'] or float('nan'):>8.2f}   "
                  f"({row.get('ms_per_frame') or float('nan'):.1f} ms per frame)")
            continue
        ref = next((r for r in rows if r["k"] == row["k"] and r["model"] == row["model"] and r["b"] == 1), None)
        speedup = ref["stage2_s"] / row["stage2_s"] if ref and ref.get("stage2_s") and row.get("stage2_s") else float("nan")
        print(f"{row['k']:>3} {row['model']:>12} {row['b']:>3} {row['time_s'] or float('nan'):>8.2f} "
              f"{row.get('stage2_s', float('nan')):>9.2f} {row.get('stage2_ms_per_crop') or float('nan'):>8.2f} {speedup:>6.2f}x")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("data", type=Path)
    p.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--frames", type=int, default=100)
    p.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--models", nargs="+", default=["tiny", "small"], choices=sorted(MODELS))
    p.add_argument("--stage1", nargs="*", default=[], choices=["fp32", "int8"],
                   help="add a stage-1-only query per precision")
    p.add_argument("--force", action="store_true", help="regenerate existing streams")
    r = commands.add_parser("run")
    r.add_argument("data", type=Path)
    r.add_argument("--build", default="cmake-build-release-docker")
    r.add_argument("--rounds", type=int, default=3)
    r.add_argument("--only-k", type=int, nargs="+")
    s = commands.add_parser("summarize")
    s.add_argument("data", type=Path)
    for sub in (p, r, s):
        sub.add_argument("--dir", default="sweep", help="the sweep's directory under DATA")
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "summarize": summarize}[args.command](args)


if __name__ == "__main__":
    main()
