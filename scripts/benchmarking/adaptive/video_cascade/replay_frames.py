#!/usr/bin/env python3
"""Serve a frame CSV to a NES TCP source at a fixed frame rate, like a camera would.

Listens on --port, waits for the TCP source to connect, then writes one line every 1/--fps
seconds on an absolute schedule (no drift from slow writes), and closes the connection after the
last frame, which ends the query gracefully. The pace is by frame index: the Waymo timestamps
jump between segments, so replaying them literally would stall for months.

Usage: python replay_frames.py FRAMES.csv [--port 9100 --fps 10 --repeat 1]
"""

import argparse
import socket
import time


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("frames")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--repeat", type=int, default=1, help="replay the file this many times")
    parser.add_argument("--accept-timeout", type=float, default=300.0, help="give up if no source connects (s)")
    args = parser.parse_args()

    with socket.create_server((args.host, args.port)) as server:
        print(f"waiting for the TCP source on {args.host}:{args.port}", flush=True)
        server.settimeout(args.accept_timeout)
        try:
            connection, peer = server.accept()
        except socket.timeout:
            raise SystemExit(f"no TCP source connected within {args.accept_timeout:g} s")
        connection.settimeout(None)
    with connection:
        print(f"connected to {peer[0]}:{peer[1]}, replaying at {args.fps:g} FPS", flush=True)
        period = 1.0 / args.fps
        start = time.monotonic()
        sent = late = 0
        for _ in range(args.repeat):
            with open(args.frames, "rb") as f:
                for line in f:
                    due = start + sent * period
                    delay = due - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                    elif delay < -period:
                        late += 1
                    connection.sendall(line)
                    sent += 1
        connection.shutdown(socket.SHUT_WR)
    elapsed = time.monotonic() - start
    print(f"sent {sent} frames in {elapsed:.1f} s ({sent / elapsed:.2f} FPS), {late} more than one period late")


if __name__ == "__main__":
    main()
