import numpy as np

from wavesense.loc.preprocess import K_SC, NodePCA, hampel, sanitize_phase, windows
from wavesense.loc.seqmodels import summary


def test_sanitize_phase_removes_linear_trend():
    rng = np.random.default_rng(0)
    H = np.ones((5, 64), complex)
    idx = np.arange(64); sc = np.where(idx < 32, idx, idx - 64)
    H = H * np.exp(1j * (0.3 * sc + 1.1))[None, :]
    out = sanitize_phase(H)
    assert out.shape == (5, 52)
    assert np.allclose(out, 0, atol=1e-9)
    assert K_SC[0] == -26 and K_SC[-1] == 26


def test_hampel_replaces_spike_only():
    x = np.ones((50, 2)); x[20, 0] = 100.0
    y = hampel(x, 7, 3.0)
    assert y[20, 0] == 1.0 and np.array_equal(y[:, 1], x[:, 1])


def test_pca_and_windows_shapes():
    X = np.random.default_rng(1).normal(size=(1000, 4, 104)).astype(np.float32)
    p = NodePCA(12).fit(X)
    Z = p.transform(X)
    assert Z.shape == (1000, 48)
    lab = np.zeros((1000, 3)); lab[:100] = np.nan
    Xw, Yw, Pw, idx = windows(Z, lab, np.zeros(1000, int), 100.0, 2.0, 1.0)
    assert Xw.shape[1:] == (200, 48) and len(Xw) == 9
    assert summary(Xw).shape == (9, 192)
