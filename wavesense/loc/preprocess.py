"""CSI preprocessing: phase sanitization (Eq. 2), Hampel filter, per-node PCA, windowing."""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

_IDX = np.arange(64)
SC_INDEX = np.where(_IDX < 32, _IDX, _IDX - 64)
VALID = (SC_INDEX != 0) & (np.abs(SC_INDEX) <= 26)           # 52 usable HT20 subcarriers
ORDER = np.argsort(SC_INDEX[VALID])                            # sort -26..26
K_SC = SC_INDEX[VALID][ORDER].astype(np.float64)              # m_i in Eq. (2)


def load_session(path: str) -> Dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    return d


def session_csi(d: Dict, max_hold: float = 0.2) -> np.ndarray:
    """Complex CSI (F, K, 64). Gaps up to max_hold seconds repeat the last frame; longer gaps are NaN."""
    H = iq_to_complex(d["iq"]).astype(np.complex64)
    valid = d["valid"]
    hold = int(round(max_hold * float(d["meta"]["rate"])))
    F = len(H)
    for k in range(H.shape[1]):
        idx = np.where(valid[:, k], np.arange(F), -1)
        last = np.maximum.accumulate(idx)
        age = np.arange(F) - last
        ok = (last >= 0) & (age <= hold)
        H[ok, k] = H[last[ok], k]
        H[~ok, k] = np.nan
    return H


def save_session(path: str, t, iq, valid, rssi, label, posture, meta: Dict) -> None:
    """iq (F, K, 128) int8 raw [imag, real] pairs; valid (F, K) bool (False = no frame / gap)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, t=t, iq=iq.astype(np.int8), valid=valid.astype(bool), rssi=rssi.astype(np.float32),
                        label=label.astype(np.float32), posture=posture.astype(np.int8),
                        meta=json.dumps(meta))


def iq_to_complex(iq: np.ndarray) -> np.ndarray:
    """int8 [imag, real] pairs (..., 128) -> complex (..., 64)."""
    iq = iq.astype(np.float32)
    return iq[..., 1::2] + 1j * iq[..., 0::2]


def sanitize_phase(H: np.ndarray) -> np.ndarray:
    """Eq. (2): remove the linear phase trend across the N usable subcarriers.

    phi_hat_i = phi_i - a*m_i - b, with a = (phi_N - phi_1)/(m_N - m_1), b = mean_i(phi_i),
    where phi_i is the unwrapped measured phase of subcarrier index m_i. Removes CFO/STO/SFO terms.
    """
    ph = np.unwrap(np.angle(H[..., VALID][..., ORDER]), axis=-1)
    a = (ph[..., -1:] - ph[..., :1]) / (K_SC[-1] - K_SC[0])
    b = ph.mean(axis=-1, keepdims=True)
    res = ph - a * K_SC - b
    return np.angle(np.exp(1j * res))      # wrap: removes 2*pi unwrap slips at deep fades


def amplitude(H: np.ndarray) -> np.ndarray:
    return np.abs(H[..., VALID][..., ORDER])


def hampel(x: np.ndarray, window: int = 7, n_sigma: float = 3.0) -> np.ndarray:
    """Hampel filter along axis 0 (time): replace samples > n_sigma*1.4826*MAD from the median."""
    half = window // 2
    pad = np.pad(x, [(half, half)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, window, axis=0)   # (T, ..., window)
    med = np.median(win, axis=-1)
    mad = 1.4826 * np.median(np.abs(win - med[..., None]), axis=-1)
    out = x.copy()
    bad = np.abs(x - med) > n_sigma * mad + 1e-9
    out[bad] = med[bad]
    return out


def _raw_features(H: np.ndarray, hampel_window: int = 7):
    amp = hampel(amplitude(H), hampel_window)
    amp = amp / (np.linalg.norm(amp, axis=-1, keepdims=True) / np.sqrt(amp.shape[-1]) + 1e-9)  # AGC removal
    ph = hampel(sanitize_phase(H), hampel_window)
    return amp, ph


def reference_stats(H: np.ndarray, ref_mask: np.ndarray, hampel_window: int = 7):
    """Empty-room reference (per-node, per-subcarrier amplitude median and mean phase) from frames ref_mask."""
    amp, ph = _raw_features(H, hampel_window)
    return (np.nanmedian(amp[ref_mask], axis=0).astype(np.float32),
            np.angle(np.nanmean(np.exp(1j * ph[ref_mask]), axis=0)).astype(np.float32))


def node_features(H: np.ndarray, hampel_window: int = 7, ref_mask: Optional[np.ndarray] = None,
                  ref: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> np.ndarray:
    """(F, K, 64) complex -> (F, K, 104): [Hampel-filtered amplitude (AGC-normalised), sanitized phase].

    If ref_mask (F,) marks an empty-room segment of the same session, its per-subcarrier median is
    subtracted (amplitude) / phase-rotated out (phase), so features describe the change caused by the person.
    A precomputed reference (from reference_stats) can be passed as `ref` instead (live use).
    """
    amp, ph = _raw_features(H, hampel_window)
    if ref is None and ref_mask is not None and ref_mask.any():
        ref = (np.nanmedian(amp[ref_mask], axis=0), np.angle(np.nanmean(np.exp(1j * ph[ref_mask]), axis=0)))
    if ref is not None:
        amp = amp - ref[0]
        ph = np.angle(np.exp(1j * (ph - ref[1])))
    return np.concatenate([amp, ph], axis=-1).astype(np.float32)


class NodePCA:
    """Per-node standardisation + PCA (fit on training sessions only)."""

    def __init__(self, n_components: int = 12):
        self.n = n_components
        self.mu = self.sd = self.W = None
        self.explained: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "NodePCA":           # X (F, K, D)
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-6
        K = X.shape[1]
        self.W, ev = [], []
        for k in range(K):
            Z = (X[:, k] - self.mu[k]) / self.sd[k]
            _, s, vt = np.linalg.svd(Z[:: max(1, len(Z) // 20000)], full_matrices=False)
            self.W.append(vt[: self.n].T)
            var = s ** 2
            ev.append(var[: self.n].sum() / var.sum())
        self.W = np.stack(self.W)
        self.explained = np.array(ev)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:     # -> (F, K*n)
        Z = (X - self.mu) / self.sd
        return np.einsum("fkd,kdn->fkn", Z, self.W).reshape(len(X), -1).astype(np.float32)


def windows(feat: np.ndarray, label: np.ndarray, posture: np.ndarray, rate: float,
            win_s: float = 2.0, stride_s: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cut (F, D) features into windows; target = label at the window end; skip windows with gaps/unlabelled."""
    L, S = int(round(win_s * rate)), int(round(stride_s * rate))
    Xs, Ys, Ps, idx = [], [], [], []
    for end in range(L, len(feat) + 1, S):
        y = label[end - 1]
        if np.isnan(y).any() or not np.isfinite(feat[end - L:end]).all():
            continue
        Xs.append(feat[end - L:end]); Ys.append(y); Ps.append(posture[end - 1]); idx.append(end - 1)
    return np.stack(Xs), np.stack(Ys), np.array(Ps), np.array(idx)
