"""web8 VERIFY: agree/disagree of conjugate linear-recurrent nets over T=256 (slow-mode change)."""
from __future__ import annotations
import numpy as np

N, M, P, T, K = 32, 4, 2, 256, 6
EPS = 0.1   # gate: RMS output divergence at T must exceed EPS * RMS output of net_a at T

def _blocks(rng, lam_s, lam_m):
    # modal A0: index 0 = slow mode, 1 = medium mode, 2 = fast mode, rest random (real + rotations)
    lams = [lam_s, lam_m, rng.uniform(0.6, 0.85)]
    A0 = np.zeros((N, N)); i = 0
    for l in lams:
        A0[i, i] = l; i += 1
    while i < N:
        if i + 1 < N and rng.random() < 0.5:
            r = rng.uniform(0.3, 0.95); th = rng.uniform(0.1, 1.2)
            A0[i:i+2, i:i+2] = r * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); i += 2
        else:
            A0[i, i] = rng.uniform(-0.9, 0.95); i += 1
    return A0

def markov(A, B, C, T=T):
    out = np.empty((T, C.shape[0], B.shape[1])); X = B.copy()
    for k in range(T):
        out[k] = C @ X; X = A @ X
    return out

def div_curve(a, b):
    Ma, Mb = markov(*a), markov(*b)
    d2 = np.cumsum(((Ma - Mb) ** 2).sum(axis=(1, 2)))
    y2 = np.cumsum((Ma ** 2).sum(axis=(1, 2)))
    return np.sqrt(d2 / y2[-1]) / EPS   # divergence at t, in units of the gate eps*Y_T

def _basis(rng):
    Q1, _ = np.linalg.qr(rng.normal(size=(N, N))); Q2, _ = np.linalg.qr(rng.normal(size=(N, N)))
    return Q1 @ np.diag(np.exp(rng.normal(0, 0.35, N))) @ Q2

def make_pair(rng, disagree):
    for _ in range(200):
        lam_s = rng.uniform(0.998, 0.9993); lam_m = rng.uniform(0.965, 0.982)
        A0 = _blocks(rng, lam_s, lam_m)
        B0 = rng.normal(size=(N, M)) / np.sqrt(M); C0 = rng.normal(size=(P, N)) / np.sqrt(N)
        dB = np.zeros((N, M))
        row = 0 if disagree else 1
        dB[row] = rng.normal(size=M); dB[2] = rng.normal(size=M) * rng.uniform(0.0, 1.0)
        Sa, Sb = _basis(rng), _basis(rng)
        def net(S, Bm):
            Si = np.linalg.inv(S); return (S @ A0 @ Si, S @ Bm, C0 @ Si)
        base = div_curve((A0, B0, C0), (A0, B0 + dB, C0))[-1]
        target = rng.uniform(1.25, 1.7) if disagree else rng.uniform(0.5, 0.82)
        dB *= target / base
        a = net(Sa, B0); b = net(Sb, B0 + dB)
        curve = div_curve(a, b)
        ok = (1.2 <= curve[-1] <= 1.8) if disagree else (0.45 <= curve[-1] <= 0.85)
        if ok:
            return a, b, curve
    raise RuntimeError("admission failed")

def make_instance(seed):
    rng = np.random.default_rng(seed)
    labels = np.array([1, 1, 1, 0, 0, 0]); rng.shuffle(labels)
    pairs = [make_pair(rng, bool(l)) for l in labels]
    return labels, pairs
