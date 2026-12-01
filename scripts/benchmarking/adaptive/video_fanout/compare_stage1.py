#!/usr/bin/env python3
"""Compare the engine's stage-1 + UNNEST output with the expected rows of a gen_stage1_test.py test, with a tolerance.

OpenVINO and onnxruntime agree only to about 1e-5 on box coordinates and confidences, so systest's exact comparison
reports a mismatch although the detections are the same. This checks what matters: every frame has the same fan-out
(rows after the class/confidence filter), and the rows agree within --atol after sorting each frame's rows.

Usage: python compare_stage1.py TEST.test SINK_OUTPUT.csv [--atol 1e-3]
"""

import argparse
import sys
from collections import Counter

import numpy as np


def rows(lines):
    return [[float(x) for x in line.split(",")] for line in lines if line.strip() and line.strip()[0].isdigit()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("test")
    parser.add_argument("actual")
    parser.add_argument("--atol", type=float, default=1e-3)
    args = parser.parse_args()

    expected = rows(open(args.test).read().split("----\n", 1)[1].splitlines())
    actual = rows(open(args.actual).read().splitlines())
    fanout_expected = Counter(int(r[0]) for r in expected)
    fanout_actual = Counter(int(r[0]) for r in actual)
    frames = sorted(set(fanout_expected) | set(fanout_actual))
    differing = [t for t in frames if fanout_expected[t] != fanout_actual[t]]
    print(f"{len(actual)} rows (expected {len(expected)}), {len(frames)} frames, {len(differing)} with a different fan-out")
    if differing:
        print("frames with a different fan-out (timestamp: expected/actual):",
              ", ".join(f"{t}: {fanout_expected[t]}/{fanout_actual[t]}" for t in differing[:20]))
        sys.exit(1)
    key = lambda r: (r[0], r[1], round(r[2], 3))
    diff = np.abs(np.array(sorted(actual, key=key)) - np.array(sorted(expected, key=key)))
    print(f"max abs difference: class {diff[:, 1].max():.2g}, confidence {diff[:, 2].max():.2g}, box {diff[:, 3:].max():.2g} px")
    if diff.max() > args.atol:
        sys.exit(1)
    print("ok")


if __name__ == "__main__":
    main()
