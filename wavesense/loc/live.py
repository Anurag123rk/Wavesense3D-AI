"""Live 3D localization from a model trained on your own recorded sessions.

Train (after recording, e.g. H1):
    python -m wavesense.loc.live train data/loc/H1.npz --out models/loc-home.pkl

Use in the dashboard:
    python -m wavesense serve --config config/room.home.json --loc-model models/loc-home.pkl

The dashboard dot (x, y) and height (z) then come from this model. The empty-room reference is taken from the
last training session; pressing "Capture baseline" in the dashboard (room empty) replaces it with a fresh one.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from collections import deque
from typing import Dict, List, Optional

import numpy as np

from . import EMPTY
from .preprocess import NodePCA, iq_to_complex, load_session, node_features, reference_stats, session_csi, windows


def train_locator(paths: List[str], out: str, model: str = "Random forest", pca_n: int = 12, win_s: float = 2.0,
                  stride_s: float = 0.5, max_hold: float = 1.0) -> Dict:
    from .seqmodels import MODELS
    sess = []
    for p in paths:
        s = load_session(p)
        H = session_csi(s, max_hold=max_hold)
        ref_mask = s["posture"] == EMPTY
        if not ref_mask.any():
            raise SystemExit(f"{p}: no empty-room segment")
        ref = reference_stats(H, ref_mask)
        s["feat"] = node_features(H, ref=ref)
        s["ref"] = ref
        sess.append(s)
    rate = float(sess[0]["meta"]["rate"])
    node_ids = [int(n["id"]) for n in sess[0]["meta"]["nodes"]]
    pca = NodePCA(pca_n).fit(np.concatenate([s["feat"][np.isfinite(s["feat"]).all((1, 2))] for s in sess]))
    Xs, Ys = [], []
    for s in sess:
        f = pca.transform(np.nan_to_num(s["feat"], nan=0.0))
        f[~np.isfinite(s["feat"]).all((1, 2))] = np.nan
        lab = s["label"].copy()
        lab[s["posture"] == EMPTY] = np.nan
        lab[s["posture"] == 3] = np.nan
        X, Y = windows(f, lab, s["posture"], rate, win_s, stride_s)[:2]
        Xs.append(X); Ys.append(Y)
    X, Y = np.concatenate(Xs), np.concatenate(Ys)
    if len(X) < 10:
        raise SystemExit(f"only {len(X)} training windows - record more / check node frame rates")
    t = time.perf_counter()
    m = MODELS[model]().fit(X, Y)
    train_s = time.perf_counter() - t
    bundle = {"model": m, "model_name": model, "pca": pca, "ref": sess[-1]["ref"], "rate": rate, "win_s": win_s,
              "max_hold": max_hold, "node_ids": node_ids, "sessions": [os.path.basename(p) for p in paths],
              "room": sess[0]["meta"].get("room"), "windows": int(len(X)), "train_s": train_s,
              "created": time.strftime("%Y-%m-%d %H:%M")}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(bundle, f)
    return bundle


class LiveLocator:
    """Keeps the last few seconds of raw CSI per node and predicts (x, y, z) from them."""

    def __init__(self, path: str):
        with open(path, "rb") as f:
            b = pickle.load(f)
        self.path, self.b = path, b
        self.name = os.path.basename(path)
        self.rate, self.win_s, self.max_hold = b["rate"], b["win_s"], b["max_hold"]
        self.node_ids = b["node_ids"]
        self.ref = b["ref"]
        keep = self.win_s + self.max_hold + 1.0
        self.buf = {nid: deque(maxlen=int(keep * 250)) for nid in self.node_ids}

    def push(self, node_id: int, t: float, iq: np.ndarray) -> None:
        d = self.buf.get(int(node_id))
        if d is not None and len(iq) >= 128:
            d.append((t, iq[:128].astype(np.int8)))

    def _grid(self, now: float, seconds: float) -> Optional[np.ndarray]:
        """Sample-and-hold every node onto a common grid ending at `now`; None if a node has a long gap."""
        n = int(round(seconds * self.rate))
        tg = now - (np.arange(n)[::-1] / self.rate)
        H = np.zeros((n, len(self.node_ids), 64), np.complex64)
        for k, nid in enumerate(self.node_ids):
            fr = list(self.buf[nid])
            if not fr:
                return None
            ft = np.array([f[0] for f in fr])
            idx = np.searchsorted(ft, tg, side="right") - 1
            if (idx < 0).any() or (tg - ft[np.clip(idx, 0, None)] > self.max_hold).any():
                return None
            H[:, k] = iq_to_complex(np.stack([fr[i][1] for i in idx]))
        return H

    def predict(self, now: Optional[float] = None) -> Optional[np.ndarray]:
        H = self._grid(now or time.time(), self.win_s)
        if H is None:
            return None
        f = node_features(H, ref=self.ref)
        x = self.b["pca"].transform(f)[None]
        return np.asarray(self.b["model"].predict(x))[0]

    def capture_reference(self, seconds: float, now: Optional[float] = None) -> bool:
        H = self._grid(now or time.time(), min(seconds, self.win_s + self.max_hold))
        if H is None:
            return False
        self.ref = reference_stats(H, np.ones(len(H), bool))
        return True

    def info(self) -> Dict:
        return {"name": self.name, "model": self.b["model_name"], "sessions": self.b["sessions"],
                "windows": self.b["windows"], "created": self.b["created"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train a live localization model from recorded sessions")
    t.add_argument("sessions", nargs="+")
    t.add_argument("--out", default="models/loc-live.pkl")
    t.add_argument("--model", default="Random forest", help='"Random forest", "k-NN (k=5)", "1D-CNN", ...')
    t.add_argument("--max-hold", type=float, default=1.0)
    a = ap.parse_args(argv)
    b = train_locator(a.sessions, a.out, a.model, max_hold=a.max_hold)
    print(f"saved {a.out}: {b['model_name']}, {b['windows']} windows from {', '.join(b['sessions'])}, "
          f"trained in {b['train_s']:.1f} s")
    print(f"run: python -m wavesense serve --config <your room config> --loc-model {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
