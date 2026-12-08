"""Record a labelled calibration session from the ESP32-S3 nodes.

    python -m wavesense.loc.record --points points.csv --out data/loc/S1.npz --session S1 --dwell 28

A 60 s empty-room reference is recorded first (subtracted from this session's features).
points.csv columns: x,y,z,posture   (z = chest height for that posture, e.g. 1.30 stand,
0.90 sit, 0.40 lie; posture one of stand/sit/lie). The operator walks to each point, presses
Enter, holds the posture for --dwell seconds (beep at the end), then walks to the next point.
Frames are aligned onto a common --rate grid; time between points is stored as unlabelled.
"""
from __future__ import annotations

import argparse
import os
import csv
import socket
import sys
import threading
import time
from typing import Dict, List

import numpy as np

from .. import protocol
from ..config import load_config
from . import EMPTY, POSTURES
from .preprocess import save_session


class Collector(threading.Thread):
    def __init__(self, port: int):
        super().__init__(daemon=True)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", port))
        self.sock.settimeout(0.5)
        self.frames: List = []
        self.running = True

    def run(self):
        while self.running:
            try:
                data, _ = self.sock.recvfrom(2048)
            except socket.timeout:
                continue
            f = protocol.parse(data, time.time())
            if f is not None and f.n_subcarriers >= 64:
                self.frames.append((f.node_id, f.rx_time, f.iq[:128].copy(), f.rssi))


def align(frames, node_ids: List[int], t0: float, t1: float, rate: float):
    """Sample-and-hold each node's stream onto a common grid; gaps > 0.1 s become NaN."""
    t = np.arange(t0, t1, 1.0 / rate)
    K = len(node_ids)
    iq = np.zeros((len(t), K, 128), dtype=np.int8)
    valid = np.zeros((len(t), K), dtype=bool)
    rssi = np.full((len(t), K), np.nan, dtype=np.float32)
    for k, nid in enumerate(node_ids):
        fr = [f for f in frames if f[0] == nid]
        if not fr:
            continue
        ft = np.array([f[1] for f in fr])
        Q = np.stack([f[2] for f in fr])
        r = np.array([f[3] for f in fr], dtype=np.float32)
        j = np.searchsorted(ft, t, side="right") - 1
        ok = (j >= 0) & (t - ft[np.clip(j, 0, None)] < 0.1)
        iq[ok, k] = Q[j[ok]]
        valid[ok, k] = True
        rssi[ok, k] = r[j[ok]]
    return t, iq, valid, rssi


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--dwell", type=float, default=28.0)
    ap.add_argument("--rate", type=float, default=100.0)
    ap.add_argument("--empty", type=float, default=60.0, help="empty-room reference length (s)")
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--auto", type=float, default=0,
                    help="hands-free: N seconds to walk to each point instead of pressing Enter (e.g. 10)")
    ap.add_argument("--auto-leave", type=float, default=20, help="with --auto: seconds to leave the room before the reference")
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    node_ids = [int(n.get("id", i + 1)) for i, n in enumerate(cfg["nodes"])]
    pts = list(csv.DictReader(open(a.points)))
    col = Collector(a.port); col.start()
    segs = []
    print(f"Recording session {a.session}: {len(pts)} points, {a.dwell:.0f} s each. Ctrl-C to abort.")
    t0 = time.time()
    try:
        def wait(msg, secs):
            """Enter (manual) or a spoken-style countdown (--auto N): nobody needs to touch the keyboard."""
            if a.auto <= 0:
                input(msg + "; press Enter when ready ")
                return
            print(msg, flush=True)
            for k in range(int(secs), 0, -1):
                print(f"   starting in {k:2d} s\a" if k <= 3 else f"   starting in {k:2d} s", end="\r", flush=True)
                time.sleep(1)
            print("   RECORDING - stay still          \a", flush=True)

        wait(f"Empty-room reference: everyone leave the room ({a.empty:.0f} s)", a.auto_leave)
        s = time.time(); time.sleep(a.empty); empty = (s, time.time())
        got = {nid: sum(1 for f in col.frames if f[0] == nid and f[1] >= s) / a.empty for nid in node_ids}
        print("   reference done  (" + "  ".join(f"node {k}: {v:.0f}/s" for k, v in got.items()) + ")\a")
        dead = [k for k, v in got.items() if v < 5]
        if dead:
            print(f"STOPPED: no CSI from node(s) {dead}. Check the hotspot, the laptop IP and `python -m wavesense probe`, "
                  "then start again.")
            return 1
        for i, p in enumerate(pts):
            wait(f"[{i+1}/{len(pts)}] go to ({p['x']}, {p['y']}) and {p['posture']}", a.auto)
            n0 = len(col.frames)
            s = time.time(); time.sleep(a.dwell); e = time.time()
            segs.append((s, e, float(p["x"]), float(p["y"]), float(p["z"]), POSTURES.index(p["posture"])))
            new = col.frames[n0:]
            rates = "  ".join(f"node {nid}: {sum(1 for f in new if f[0] == nid and f[1] >= s) / a.dwell:.0f}/s"
                              for nid in node_ids)
            print(f"   done  ({len(col.frames)} frames so far; {rates})\a")
            if any(sum(1 for f in new if f[0] == nid and f[1] >= s) < 5 * a.dwell for nid in node_ids):
                print("   WARNING: a node is below 5 frames/s - check its power / position before the next point")
    finally:
        col.running = False
    t, iq, valid, rssi = align(col.frames, node_ids, t0, time.time(), a.rate)
    label = np.full((len(t), 3), np.nan, np.float32)
    posture = np.full(len(t), -1, np.int8)
    m = (t >= empty[0] + 1.0) & (t < empty[1])
    posture[m] = EMPTY
    for s, e, x, y, z, pid in segs:
        m = (t >= s + 1.0) & (t < e)            # drop the first second (settling)
        label[m] = (x, y, z); posture[m] = pid
    meta = {"session": a.session, "source": "real", "rate": a.rate, "room": cfg["room"],
            "nodes": cfg["nodes"], "router": cfg.get("router"), "dwell_s": a.dwell, "date": time.strftime("%Y-%m-%d")}
    try:
        save_session(a.out, t - t0, iq, valid, rssi, label, posture, meta)
    except OSError as err:
        a.out = os.path.expanduser(f"~/wavesense_{a.session}_{int(time.time())}.npz")
        print(f"could not save ({err}); saving to {a.out} instead")
        save_session(a.out, t - t0, iq, valid, rssi, label, posture, meta)
    print(f"saved {a.out}: {len(t)} grid frames, {np.isfinite(label[:,0]).sum()} labelled")


if __name__ == "__main__":
    sys.exit(main())
