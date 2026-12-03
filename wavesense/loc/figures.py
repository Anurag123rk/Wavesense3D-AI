"""Figures 4-8 for the localization study (IEEE single-column width)."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "savefig.dpi": 300, "axes.grid": True, "grid.alpha": 0.3})
W1 = 3.45  # IEEE column width (in)
COL = {"LSTM": "#1f77b4", "GRU": "#ff7f0e", "1D-CNN": "#2ca02c", "MLP": "#d62728", "Random forest": "#9467bd",
       "k-NN (k=5)": "#8c564b", "Centre baseline": "#7f7f7f"}


def _save(fig, out, name, simulated):
    if simulated:
        fig.text(0.5, 0.005, "Simulated data", ha="center", va="bottom", fontsize=6.5, style="italic", color="#444")
    fig.savefig(os.path.join(out, name + ".png"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def _room(ax, meta, Ytr=None):
    r = meta["room"]
    ax.add_patch(plt.Rectangle((0, 0), r["width"], r["depth"], fill=False, lw=1.2, color="k"))
    for f in meta.get("furniture", []):
        ax.add_patch(plt.Rectangle((f["x"], f["y"]), f["w"], f["d"], color="#cccccc", zorder=0))
    for i, n in enumerate(meta["nodes"]):
        ax.plot(n["x"], n["y"], "s", color="#d62728", ms=6, zorder=5)
        ax.annotate(f"N{i+1}", (n["x"], n["y"]), textcoords="offset points", xytext=(5, 4), fontsize=7)
    if meta.get("router"):
        ax.plot(meta["router"]["x"], meta["router"]["y"], "^", color="k", ms=7, zorder=5)
        ax.annotate("AP", (meta["router"]["x"], meta["router"]["y"]), textcoords="offset points", xytext=(5, -9), fontsize=7)
    ax.set_xlim(-0.3, r["width"] + 0.3); ax.set_ylim(-0.3, r["depth"] + 0.3)
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")


def make_figures(out, tr, te, res, base, Ytr, Yte, sess, rows3, rows4, pca, win, models, simulated):
    best = models[0]
    meta = tr[0]["meta"]
    # Fig. 4 room layout and calibration grid
    fig, ax = plt.subplots(figsize=(W1, W1 * 0.8))
    _room(ax, meta)
    g = np.unique(np.round(Ytr[:, :2], 2), axis=0)
    ax.plot(g[:, 0], g[:, 1], "o", ms=3.5, mfc="none", color="#1f77b4", label="calibration point")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, frameon=False)
    _save(fig, out, "fig4_layout", simulated)

    # Fig. 5 true path vs estimate (labelled walking segment of the first test session, if any)
    s = te[0]
    X, Y, P, idx = win(s, labelled_only=False)
    m = P == 3
    fig, ax = plt.subplots(figsize=(W1, W1 * 0.8))
    _room(ax, meta)
    if m.sum() > 5:
        pred = res[best]["model"].predict(X[m])
        seg = np.split(np.arange(m.sum()), np.where(np.diff(idx[m]) > int(meta["rate"] * 1.5))[0] + 1)
        seg = max(seg, key=len)
        ax.plot(Y[m][seg, 0], Y[m][seg, 1], "-", color="k", lw=1.2, label="true path")
        ax.plot(pred[seg, 0], pred[seg, 1], ".-", color=COL[best], lw=0.8, ms=3, label=f"{best} estimate")
        e = np.linalg.norm(pred[seg] - Y[m][seg], axis=1)
        ax.set_title(f"{s['name']}: walking segment, median 3D error {np.median(e):.2f} m")
    else:  # no labelled walking: per-point median estimate vs truth
        for p in np.unique(Yte[sess == 0], axis=0):
            mm = (sess == 0) & np.all(Yte == p, axis=1)
            q = np.median(res[best]["pred"][mm], axis=0)
            ax.annotate("", q[:2], p[:2], arrowprops=dict(arrowstyle="->", color=COL[best], lw=0.8))
            ax.plot(*p[:2], "ko", ms=3)
        ax.set_title(f"{s['name']}: true point (dot) to median {best} estimate (arrow)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
    _save(fig, out, "fig5_path", simulated)

    # Fig. 6 CDF of 3D error
    fig, ax = plt.subplots(figsize=(W1, W1 * 0.72))
    for n in models + ["Centre baseline"]:
        e = np.sort(base["err3"] if n == "Centre baseline" else res[n]["err3"])
        ax.plot(e, np.arange(1, len(e) + 1) / len(e), color=COL[n], lw=1.6 if n == best else 1.0,
                ls="--" if n == "Centre baseline" else "-", label=n)
    ax.set_xlabel("3D error (m)"); ax.set_ylabel("CDF"); ax.set_xlim(0, 4); ax.set_ylim(0, 1)
    ax.legend(loc="lower right", frameon=True)
    _save(fig, out, "fig6_cdf", simulated)

    # Fig. 7 median error vs training time
    fig, ax = plt.subplots(figsize=(W1, W1 * 0.68))
    for r in rows4[:-1]:
        ax.errorbar(r["train_s"], r["median"], yerr=r["ci"], fmt="o", color=COL[r["model"]], capsize=2, ms=4)
        ax.annotate(r["model"], (r["train_s"], r["median"]), textcoords="offset points", xytext=(5, 3), fontsize=7)
    ax.axhline(rows4[-1]["median"], color=COL["Centre baseline"], ls="--", lw=0.8)
    ax.annotate("centre baseline", (ax.get_xlim()[0], rows4[-1]["median"]), xytext=(3, -9), textcoords="offset points", fontsize=7)
    ax.set_xscale("log"); ax.set_xlabel("training time on CPU (s, log scale)"); ax.set_ylabel("median 3D error (m)")
    _save(fig, out, "fig7_time", simulated)

    # Fig. 8 per-session errors of the best model
    fig, ax = plt.subplots(figsize=(W1, W1 * 0.62))
    labs = [r["session"] for r in rows3]; x = np.arange(len(labs)); w = 0.27
    for j, (k, nm, c) in enumerate([("median", "median 3D", "#1f77b4"), ("p90", "P90 3D", "#ff7f0e"), ("mz", "median |Z|", "#2ca02c")]):
        v = [r[k] for r in rows3]
        ax.bar(x + (j - 1) * w, v, w, label=nm, color=c, yerr=[r["ci"] for r in rows3] if k == "median" else None, capsize=2)
    ax.set_xticks(x, labs); ax.set_ylabel("error (m)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    _save(fig, out, "fig8_sessions", simulated)
