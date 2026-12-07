"""Within-session split of one recorded session (used when only one session exists).

    python tools/split_session.py data/loc/S1.npz --frac 0.6 --gap 3

For every dwell point, the first `frac` of its labelled time goes to <name>_train.npz and the rest to
<name>_test.npz, with `gap` seconds unlabelled in between so no window spans both. The empty-room
reference is kept in both files. Results from this split are within-session (optimistic) and must be
reported as such.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from wavesense.loc.preprocess import save_session  # noqa: E402


def segments(label: np.ndarray):
    ok = np.isfinite(label[:, 0])
    i, n = 0, len(label)
    while i < n:
        if not ok[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and ok[j + 1] and np.linalg.norm(label[j + 1] - label[i]) < 0.2:
            j += 1
        yield i, j + 1
        i = j + 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--frac", type=float, default=0.6)
    ap.add_argument("--gap", type=float, default=3.0, help="seconds left unlabelled between the two parts")
    a = ap.parse_args()
    d = np.load(a.session)
    meta = json.loads(str(d["meta"]))
    rate = float(meta.get("rate", 50))
    g = int(round(a.gap * rate))
    lab_tr, lab_te = d["label"].copy(), d["label"].copy()
    pos_tr, pos_te = d["posture"].copy(), d["posture"].copy()
    n_seg = 0
    for s, e in segments(d["label"]):
        cut = s + int((e - s) * a.frac)
        lab_tr[cut:e] = np.nan; pos_tr[cut:e] = -1
        lab_te[s:min(cut + g, e)] = np.nan; pos_te[s:min(cut + g, e)] = -1
        n_seg += 1
    base = os.path.splitext(a.session)[0]
    for suffix, lab, pos in (("train", lab_tr, pos_tr), ("test", lab_te, pos_te)):
        m = dict(meta, session=f"{meta.get('session', 'S')}-{suffix}",
                 split=f"within-session {suffix}, frac={a.frac}, gap={a.gap}s")
        out = f"{base}_{suffix}.npz"
        save_session(out, d["t"], d["iq"], d["valid"], d["rssi"], lab, pos, m)
        print(f"{out}: {np.isfinite(lab[:, 0]).sum()} labelled frames")
    print(f"{n_seg} dwell points split")
    return 0


if __name__ == "__main__":
    sys.exit(main())
