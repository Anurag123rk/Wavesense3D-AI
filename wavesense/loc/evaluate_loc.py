"""Train on S1-S3, test on S4-S6; write Tables III-IV (CSV + LaTeX) and Figs. 4-8.

    python -m wavesense.loc.evaluate_loc --train data/loc/S1.npz data/loc/S2.npz data/loc/S3.npz \
        --test data/loc/S4.npz data/loc/S5.npz data/loc/S6.npz --out results/loc

If the sessions are simulated (meta.source == "simulated") every figure is footed "Simulated data".
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np

from . import EMPTY, POSTURES
from .preprocess import NodePCA, load_session, node_features, session_csi, windows
from .seqmodels import MODELS, run

ORDER = ["LSTM", "GRU", "1D-CNN", "MLP", "Random forest", "k-NN (k=5)"]


def prepare(paths: List[str], reference: bool = True, max_hold: float = 0.2):
    out = []
    for p in paths:
        s = load_session(p)
        ref = (s["posture"] == EMPTY) if reference else None
        if reference and not ref.any():
            raise SystemExit(f"{p}: no empty-room segment; record one or pass --no-reference")
        H = session_csi(s, max_hold=max_hold)
        cov = np.isfinite(H[..., 0]).mean(0)
        print(f"{os.path.basename(p)}: per-node coverage after {max_hold}s hold: " + "  ".join(f"{c:.2f}" for c in cov))
        s["feat"] = node_features(H, ref_mask=ref)
        del s["iq"]
        s["path"] = p
        s["name"] = s["meta"].get("session", os.path.basename(p))
        out.append(s)
    return out


def boot_ci(e: np.ndarray, n: int = 1000, seed: int = 0) -> float:
    """Half-width of the 95% bootstrap CI of the median (resampling dwell points, i.e. blocks)."""
    rng = np.random.default_rng(seed)
    meds = [np.median(rng.choice(e, len(e))) for _ in range(n)]
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return float((hi - lo) / 2)


def block_ci(e: np.ndarray, blocks: np.ndarray, n: int = 1000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    ub = np.unique(blocks)
    groups = [e[blocks == b] for b in ub]
    meds = [np.median(np.concatenate([groups[i] for i in rng.integers(0, len(ub), len(ub))])) for _ in range(n)]
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return float((hi - lo) / 2)


def stats(err3, dxyz) -> Dict:
    return {"median": float(np.median(err3)), "p90": float(np.percentile(err3, 90)),
            "mx": float(np.median(np.abs(dxyz[:, 0]))), "my": float(np.median(np.abs(dxyz[:, 1]))),
            "mz": float(np.median(np.abs(dxyz[:, 2])))}


def device_name() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    import platform
    return platform.processor() or platform.machine()


def unseen_positions(a, Xtr, Ytr, Xte, Yte, blk) -> Dict:
    """Hold out every Nth grid point (x, y) from training; test only on windows at those points."""
    xy = np.unique(np.round(Ytr[:, :2], 1), axis=0)        # grid points (labels may carry small jitter)
    held = xy[::a.holdout_every]
    def at(Y):                                              # within 0.25 m of a held-out point
        return (np.linalg.norm(Y[:, None, :2] - held[None], axis=2) < 0.25).any(1)
    keep, test = ~at(Ytr), at(Yte)
    if not test.any() or keep.sum() < 10:
        print("unseen-position test skipped: no test windows at held-out points")
        return None
    out = {"held_out_points": held.tolist(), "train_windows": int(keep.sum()), "test_windows": int(test.sum()), "models": {}}
    for name in dict.fromkeys(m for m in (a.models[0], "Random forest") if m in MODELS):
        r = run(name, Xtr[keep], Ytr[keep], Xte[test], seed=a.seed, max_epochs=a.max_epochs)
        e = np.linalg.norm(r["pred"] - Yte[test], axis=1)
        out["models"][name] = {"median": float(np.median(e)), "p90": float(np.percentile(e, 90)),
                               "ci": block_ci(e, blk[test])}
        print(f"unseen {name:14s} med {np.median(e):.3f}  p90 {np.percentile(e,90):.3f}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--out", default="results/loc")
    ap.add_argument("--pca", type=int, default=12)
    ap.add_argument("--win", type=float, default=2.0)
    ap.add_argument("--stride", type=float, default=1.0)
    ap.add_argument("--models", nargs="+", default=ORDER)
    ap.add_argument("--max-epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-hold", type=float, default=0.2,
                    help="repeat the last frame across gaps up to this many seconds (raise for low-rate nodes)")
    ap.add_argument("--no-reference", action="store_true", help="do not subtract the empty-room reference")
    ap.add_argument("--holdout-every", type=int, default=5,
                    help="unseen-position test: hold out every Nth grid point (x, y) from training (0 = off)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    tr, te = prepare(a.train, not a.no_reference, a.max_hold), prepare(a.test, not a.no_reference, a.max_hold)
    rate = float(tr[0]["meta"]["rate"])
    simulated = any(s["meta"].get("source") == "simulated" for s in tr + te)
    pca = NodePCA(a.pca).fit(np.concatenate([s["feat"][np.isfinite(s["feat"]).all((1, 2))] for s in tr]))

    def win(s, labelled_only=True):
        f = pca.transform(np.nan_to_num(s["feat"], nan=0.0))
        f[~np.isfinite(s["feat"]).all((1, 2))] = np.nan
        lab = s["label"].copy()
        if labelled_only:
            lab[s["posture"] == 3] = np.nan        # walking frames are not training/test targets
        lab[s["posture"] == EMPTY] = np.nan
        return windows(f, lab, s["posture"], rate, a.win, a.stride)

    Xtr, Ytr, _, _ = map(np.concatenate, zip(*[win(s)[:4] for s in tr]))
    W = [win(s) for s in te]
    Xte = np.concatenate([w[0] for w in W]); Yte = np.concatenate([w[1] for w in W])
    Pte = np.concatenate([w[2] for w in W])
    sess = np.concatenate([np.full(len(w[0]), i) for i, w in enumerate(W)])
    # dwell-point id for block bootstrap: consecutive windows with the same label
    blk = np.concatenate([[0], np.cumsum(np.any(np.diff(Yte, axis=0) != 0, axis=1))]) 
    info = {"reference": not a.no_reference, "train_windows": int(len(Xtr)), "test_windows": int(len(Xte)), "rate": rate,
            "pca_explained": pca.explained.round(3).tolist(), "simulated": simulated,
            "window_shape": list(Xtr.shape[1:]), "device": device_name()}
    print(json.dumps(info))

    res = {}
    for name in a.models:
        r = run(name, Xtr, Ytr, Xte, seed=a.seed, max_epochs=a.max_epochs)
        d = r["pred"] - Yte
        r["err3"] = np.linalg.norm(d, axis=1); r["d"] = d
        res[name] = r
        print(f"{name:14s} med {np.median(r['err3']):.3f}  p90 {np.percentile(r['err3'],90):.3f}  "
              f"z {np.median(np.abs(d[:,2])):.3f}  train {r['train_s']:.1f}s  infer {r['infer_ms']:.2f}ms  ep {r['epochs']}")
    # baselines: room centre of the calibration grid (training mean) and mean-height guess
    c = Ytr.mean(0)
    dc = np.tile(c, (len(Yte), 1)) - Yte
    base = {"err3": np.linalg.norm(dc, axis=1), "d": dc}
    # constant-height predictor: best model's X/Y with Z fixed at the training mean height
    best0 = a.models[0]
    dh = res[best0]["d"].copy(); dh[:, 2] = c[2] - Yte[:, 2]
    consth = {"err3": np.linalg.norm(dh, axis=1), "d": dh}

    best = a.models[0]
    rows3 = []
    for i, w in enumerate(W + [None]):
        m = sess == i if w is not None else np.ones(len(sess), bool)
        st = stats(res[best]["err3"][m], res[best]["d"][m])
        st["ci"] = block_ci(res[best]["err3"][m], blk[m])
        st["session"] = te[i]["name"] if w is not None else "All"
        rows3.append(st)
    rows4 = []
    for name in a.models:
        r = res[name]
        rows4.append({"model": name, "median": float(np.median(r["err3"])), "p90": float(np.percentile(r["err3"], 90)),
                      "z": float(np.median(np.abs(r["d"][:, 2]))), "train_s": r["train_s"], "infer_ms": r["infer_ms"],
                      "ci": block_ci(r["err3"], blk)})
    rows4.append({"model": "Centre baseline", "median": float(np.median(base["err3"])),
                  "p90": float(np.percentile(base["err3"], 90)), "z": float(np.median(np.abs(dc[:, 2]))),
                  "train_s": None, "infer_ms": None, "ci": block_ci(base["err3"], blk)})
    rows4.append({"model": f"{best} X/Y + constant Z", "median": float(np.median(consth["err3"])),
                  "p90": float(np.percentile(consth["err3"], 90)), "z": float(np.median(np.abs(dh[:, 2]))),
                  "train_s": None, "infer_ms": None, "ci": block_ci(consth["err3"], blk)})
    unseen = unseen_positions(a, Xtr, Ytr, Xte, Yte, blk) if a.holdout_every else None
    # per-posture breakdown (best model)
    post = {POSTURES[p]: stats(res[best]["err3"][Pte == p], res[best]["d"][Pte == p]) | {"n": int((Pte == p).sum())}
            for p in np.unique(Pte) if p >= 0}
    json.dump({"info": info, "table3": rows3, "table4": rows4, "posture": post, "unseen_positions": unseen,
               "epochs": {n: res[n]["epochs"] for n in a.models}, "runtime_s": time.time() - t0},
              open(os.path.join(a.out, "results.json"), "w"), indent=1)
    write_tables(a.out, rows3, rows4)
    np.savez_compressed(os.path.join(a.out, "predictions.npz"), Y=Yte, sess=sess, posture=Pte,
                        **{n.replace(" ", "_"): res[n]["pred"] for n in a.models})
    from .figures import make_figures
    make_figures(a.out, tr, te, res, base, Ytr, Yte, sess, rows3, rows4, pca, win, a.models, simulated)
    print("done in", round(time.time() - t0), "s")


def write_tables(out, rows3, rows4):
    with open(os.path.join(out, "table3.tex"), "w") as f:
        names = [r["session"] for r in rows3]
        f.write("\\begin{tabular}{l" + "c" * len(rows3) + "}\n\\hline\nStatistic & " + " & ".join(names) + " \\\\\n\\hline\n")
        for key, lab in [("median", "Median 3D (m)"), ("p90", "P90 3D (m)"), ("mx", "Median $|X|$ (m)"),
                         ("my", "Median $|Y|$ (m)"), ("mz", "Median $|Z|$ (m)"), ("ci", "95\\% CI, median 3D")]:
            pre = "$\\pm$" if key == "ci" else ""
            f.write(lab + " & " + " & ".join(f"{pre}{r[key]:.2f}" for r in rows3) + " \\\\\n")
        f.write("\\hline\n\\end{tabular}\n")
    with open(os.path.join(out, "table4.tex"), "w") as f:
        f.write("\\begin{tabular}{lcccccc}\n\\hline\nModel & Med. 3D & 95\\% CI & P90 & $Z$ & Train (s) & Infer (ms) \\\\\n\\hline\n")
        for r in rows4:
            ts = "--" if r["train_s"] is None else (f"{r['train_s']:.0f}" if r["train_s"] >= 10 else f"{r['train_s']:.1f}")
            im = "$<$0.1" if r["infer_ms"] is None else f"{r['infer_ms']:.1f}"
            f.write(f"{r['model']} & {r['median']:.2f} & $\\pm${r['ci']:.2f} & {r['p90']:.2f} & {r['z']:.2f} & {ts} & {im} \\\\\n")
        f.write("\\hline\n\\end{tabular}\n")
    import csv
    for nm, rows in (("table3.csv", rows3), ("table4.csv", rows4)):
        with open(os.path.join(out, nm), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
