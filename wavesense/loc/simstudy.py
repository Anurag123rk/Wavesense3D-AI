"""Simulation study: synthesise six labelled sessions with the physics CSI simulator.

    python -m wavesense.loc.simstudy --out data/loc_sim

The sessions follow the real recording protocol (record.py) in a 6.2 x 4.4 x 3.05 m room with four
nodes at 100 Hz: a 60 s empty-room reference, then 25 calibration points, standing at every point and sitting/lying at a subset,
30 s dwell, walking between points. Sessions differ as recordings on different days would:
multipath gains drift, a few furniture scatterers move, link SNR and AGC change, and the body's
scattering changes slightly (clothing). Test sessions (S4-S6) use points displaced up to 0.3 m
from the training grid. Every file is marked meta.source = "simulated".
"""
from __future__ import annotations

import argparse
import copy
import math
import os

import numpy as np

from .. import simulator as sim
from .preprocess import save_session

C = sim.C
ROOM = {"width": 6.2, "depth": 4.4, "height": 3.05}
NODES = [{"id": 1, "x": 0.35, "y": 0.40, "z": 1.05}, {"id": 2, "x": 5.85, "y": 0.45, "z": 1.15},
         {"id": 3, "x": 5.80, "y": 4.00, "z": 1.00}, {"id": 4, "x": 0.40, "y": 3.90, "z": 1.10}]
ROUTER = {"x": 3.10, "y": 4.25, "z": 2.00}
FURNITURE = [{"name": "desk", "x": 0.2, "y": 1.6, "w": 0.7, "d": 1.4, "z": 0.75},
             {"name": "bed", "x": 4.2, "y": 2.6, "w": 1.9, "d": 1.0, "z": 0.45},
             {"name": "cupboard", "x": 2.6, "y": 0.05, "w": 1.0, "d": 0.5, "z": 1.9}]
RATE = 100.0
# chest height (= reported Z) per posture
Z_POSTURE = {0: 1.30, 1: 0.90, 2: 0.45}


def body_points(posture: int, h: float, yaw: float, sig):
    """(dx, dy, z_abs, sigma, is_chest) scatter centres for a 1.72 m person in a posture."""
    if posture in (0, 3):     # standing / walking
        pts = [(0, 0, 0.45, sig[0]), (0, 0, Z_POSTURE[0], sig[1]), (0, 0, 1.62, sig[2])]
    elif posture == 1:        # sitting on a chair: knees forward
        pts = [(0.35, 0, 0.50, sig[0]), (0, 0, Z_POSTURE[1], sig[1]), (0, 0, 1.22, sig[2])]
    else:                     # lying on bed/floor mat, body along yaw
        pts = [(-0.6, 0, 0.42, sig[0]), (0, 0, Z_POSTURE[2], sig[1]), (0.75, 0, 0.50, sig[2])]
    c, s = math.cos(yaw), math.sin(yaw)
    return [(c * dx - s * dy, s * dx + c * dy, z, sg, i == 1) for i, (dx, dy, z, sg) in enumerate(pts)]


def scatter(scene, k, pos, chest, pts):
    node, T = scene.nodes[k], pos.shape[0]
    H = np.zeros((T, 64), np.complex128)
    for dx, dy, z, sigma, is_chest in pts:
        p3 = np.column_stack([pos[:, 0] + dx, pos[:, 1] + dy, np.full(T, z)])
        d1 = np.linalg.norm(p3 - scene.ap, axis=1); d2 = np.linalg.norm(p3 - node, axis=1)
        L = d1 + d2 + (2.0 * chest if is_chest else 0.0)
        amp = scene.lam * math.sqrt(sigma) / ((4 * math.pi) ** 1.5 * d1 * d2)
        H += amp[:, None] * np.exp(-2j * math.pi * L[:, None] * scene.freqs[None, :] / C)
    return H


def make_scene(seed: int):
    sim.N_SLOTS = 4
    cfg = {"room": ROOM, "router": ROUTER, "nodes": NODES}
    sc = sim.Scene(cfg, np.random.default_rng(seed))
    # furniture as fixed scatterers seen by every node
    sc.clutter = [[(np.array([f["x"] + f["w"] / 2, f["y"] + f["d"] / 2, f["z"] * 0.7]), 1.2) for f in FURNITURE]
                  for _ in NODES]
    sc._build_paths()
    return sc


def session_scene(base, rng, day_drift: float):
    sc = copy.deepcopy(base)
    sc.rng = rng
    for k in range(len(sc.nodes)):        # one or two scatterers (chair, bag, door) moved by up to 0.5 m
        cl = [(p + np.r_[rng.uniform(-0.5, 0.5, 2), 0.0] * (j < 2), s) for j, (p, s) in enumerate(sc.clutter[k])]
        sc.clutter[k] = cl
    sc._build_paths()
    for p in sc.paths:                     # day-to-day multipath gain drift
        p["A"] = p["A"] * (1.0 + rng.normal(0, day_drift, size=p["A"].shape))
    sc.snr_db = base.snr_db + rng.normal(0, 2.0, len(sc.nodes))
    sc.q_target = np.clip(base.q_target * rng.uniform(0.8, 1.2, len(sc.nodes)), 20, 70)
    return sc


def grid_points():
    xs, ys = np.linspace(0.9, 5.3, 5), np.linspace(0.8, 3.6, 5)
    return np.array([(x, y) for y in ys for x in xs])


def build_plan(rng, test: bool):
    g = grid_points()
    if test:
        g = g + rng.uniform(-0.3, 0.3, g.shape)
    order = rng.permutation(len(g))
    sit = set(rng.choice(len(g), 12, replace=False)); lie = set(rng.choice(len(g), 8, replace=False))
    plan = []
    for i in order:
        plan.append((g[i], 0))
        if i in sit: plan.append((g[i], 1))
        if i in lie: plan.append((g[i], 2))
    return plan


def synth_session(base, sid: int, test: bool, seed: int, dwell=(28.0, 32.0), drift=0.08):
    rng = np.random.default_rng(seed)
    sc = session_scene(base, rng, drift)
    sig = base_sig = np.array([0.4, 1.0, 0.25]) * rng.uniform(0.85, 1.15, 3)   # clothing / body
    plan = build_plan(rng, test)
    segs = [(None, None, 4, 0.0, np.full((int(60 * RATE), 3), np.nan))]   # 60 s empty-room reference first
    # segs entries: (pos (T,2), chest (T,), posture, yaw, label (T,3))
    cur = np.array([0.8, 0.3])
    for target, posture in plan:
        d = np.linalg.norm(target - cur)
        if d > 0.05:                                   # walk at ~0.8 m/s with slight sway
            T = int(max(1.0, d / rng.uniform(0.7, 0.95)) * RATE)
            s = np.linspace(0, 1, T)[:, None]
            pos = cur + s * (target - cur)
            perp = np.array([-(target - cur)[1], (target - cur)[0]]) / d
            pos = pos + 0.04 * np.sin(2 * np.pi * 0.9 * np.arange(T) / RATE)[:, None] * perp
            yaw = math.atan2(*(target - cur)[::-1])
            segs.append((pos, np.zeros(T), 3, yaw, np.column_stack([pos, np.full(T, Z_POSTURE[0])])))
        T = int(rng.uniform(*dwell) * RATE)
        # micro-motion: slow random sway (few cm) + breathing
        sway = np.cumsum(rng.normal(0, 0.0015, (T, 2)), 0); sway -= np.linspace(0, 1, T)[:, None] * sway[-1]
        pos = target + sway
        br = rng.uniform(0.2, 0.33)
        chest = 0.005 * np.sin(2 * np.pi * br * np.arange(T) / RATE + rng.uniform(0, 6.3))
        yaw = rng.uniform(-math.pi, math.pi)
        lab = np.tile(np.r_[target, Z_POSTURE[posture]], (T, 1))
        segs.append((pos, chest, posture, yaw, lab))
        cur = target
    F = sum(len(s[4]) for s in segs)
    K = len(sc.nodes)
    iq = np.zeros((F, K, 128), np.int8); rssi = np.zeros((F, K), np.float32)
    label = np.zeros((F, 3), np.float32); post = np.zeros(F, np.int8)
    o = 0
    for pos, chest, posture, yaw, lab in segs:
        T = len(lab)
        if pos is None:                       # empty room
            for k in range(K):
                p = sc.paths[k]
                q, r = sc.quantize(k, np.tile(p["A"] @ p["E"], (T, 1)))
                iq[o:o + T, k] = q; rssi[o:o + T, k] = r
            label[o:o + T] = lab; post[o:o + T] = posture; o += T
            continue
        pts = body_points(posture, 1.72, yaw, sig)
        depth = {0: 0.65, 1: 0.5, 2: 0.25, 3: 0.65}[posture]
        for k in range(K):
            p = sc.paths[k]
            att = sc._blocking(k, pos, depth)
            H = (att * p["A"][None, :]) @ p["E"] + scatter(sc, k, pos, chest, pts)
            q, r = sc.quantize(k, H)
            iq[o:o + T, k] = q; rssi[o:o + T, k] = r
        label[o:o + T] = lab; post[o:o + T] = posture
        o += T
    # packet loss: ~2% of frames missing per node, in short bursts
    valid = np.ones((F, K), bool)
    for k in range(K):
        for st in rng.integers(0, F, int(F * 0.02 / 5)):
            valid[st:st + rng.integers(1, 10), k] = False
    meta = {"session": f"S{sid}", "source": "simulated", "rate": RATE, "room": ROOM, "nodes": NODES,
            "router": ROUTER, "furniture": FURNITURE, "dwell_s": list(dwell), "drift": drift, "seed": seed,
            "n_dwells": len(plan)}
    return np.arange(F) / RATE, iq, valid, rssi, label, post, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/loc_sim")
    ap.add_argument("--seed", type=int, default=471)
    ap.add_argument("--drift", type=float, default=0.08)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    base = make_scene(a.seed)
    for sid in range(1, 7):
        t, iq, valid, rssi, label, post, meta = synth_session(base, sid, sid >= 4, a.seed * 10 + sid, drift=a.drift)
        save_session(os.path.join(a.out, f"S{sid}.npz"), t, iq, valid, rssi, label, post, meta)
        print(f"S{sid}: {len(t)/RATE/60:.1f} min, {meta['n_dwells']} dwells, labelled frames {int((post<3).sum())}, reference {int((post==4).sum())}")


if __name__ == "__main__":
    main()
