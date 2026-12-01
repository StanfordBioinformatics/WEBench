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

def make_pair(rng, disagree, ms=(0.9993, 0.9998), mm=(0.989, 0.993), fast=0.5):
    """Same per-step perturbation amplitude law for both classes; class only picks WHICH mode
    (slow: keeps integrating past T -> D_T > eps; medium: saturates -> D_T < eps)."""
    for _ in range(500):
        lam_s = rng.uniform(*ms); lam_m = rng.uniform(*mm)
        A0 = _blocks(rng, lam_s, lam_m)
        B0 = rng.normal(size=(N, M)) / np.sqrt(M); C0 = rng.normal(size=(P, N)) / np.sqrt(N)
        y_T = np.sqrt((markov(A0, B0, C0) ** 2).sum()) * EPS
        S = lambda l: np.sqrt((1 - l ** (2 * T)) / (1 - l * l))
        lo, hi = 1.2 / S(lam_s), 0.88 / S(lam_m)
        if lo >= hi:
            continue
        a = np.exp(rng.uniform(np.log(lo), np.log(hi)))     # class-independent amplitude
        row = 0 if disagree else 1
        dB = np.zeros((N, M))
        u = rng.normal(size=M); dB[row] = u / np.linalg.norm(u) * a * y_T / np.linalg.norm(C0[:, row])
        v = rng.normal(size=M); dB[2] = v / np.linalg.norm(v) * rng.uniform(0, fast) * a * y_T / np.linalg.norm(C0[:, 2])
        Sa, Sb = _basis(rng), _basis(rng)
        def net(Sm, Bm):
            Si = np.linalg.inv(Sm); return (Sm @ A0 @ Si, Sm @ Bm, C0 @ Si)
        a_net = net(Sa, B0); b_net = net(Sb, B0 + dB)
        curve = div_curve(a_net, b_net)
        if (curve[-1] >= 1.12) if disagree else (curve[-1] <= 0.9):
            return a_net, b_net, curve
    raise RuntimeError("admission failed")

def make_instance(seed):
    rng = np.random.default_rng(seed)
    labels = np.array([1, 1, 1, 0, 0, 0]); rng.shuffle(labels)
    pairs = [make_pair(rng, bool(l)) for l in labels]
    return labels, pairs
