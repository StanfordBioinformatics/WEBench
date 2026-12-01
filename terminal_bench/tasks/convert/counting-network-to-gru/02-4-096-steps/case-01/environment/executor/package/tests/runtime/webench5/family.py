"""convert-recurrent-horizon: shared definitions (trusted side; the solver never sees this file).

Source: a tied recurrent ReLU network (3 inputs, n units, 4 linear outputs, zero initial state)
    h_t = relu(W h_{t-1} + U x_t + b),   y_t = V h_t + c,   t = 1..T,   h_0 = 0.
Target: a GRU with H units in the PyTorch convention (rows r, z, n; both bias vectors; float64)
    r_t = sig(W_ir x_t + b_ir + W_hr h_{t-1} + b_hr)
    z_t = sig(W_iz x_t + b_iz + W_hz h_{t-1} + b_hz)
    n_t = tanh(W_in x_t + b_in + r_t * (W_hn h_{t-1} + b_hn))
    h_t = (1 - z_t) * n_t + z_t * h_{t-1},   yhat_t = V h_t + c,   h_0 = 0,   sig(u) = (1 + tanh(u/2)) / 2.
Pass: |yhat_t[j] - y_t[j]| <= GATE for every hidden sequence, every step t = 1..T and every output j.

Hidden sequences: M_HIDDEN sequences of T_MAX steps drawn from the public input law with a PCG64 raw stream (128-bit
seed from os.urandom, stored only in the private files); sequence i is the stream advanced by i * T_MAX draws, so the
level with horizon T grades the first T steps of the same 16 sequences (matched instances, nested prefixes).
"""
import hashlib

import numpy as np

N_IN = 3
N_OUT = 4
T_MAX = 1 << 20
LEVEL_T = {1: 1 << 8, 2: 1 << 12, 3: 1 << 16, 4: 1 << 20}
CHECKPOINTS = (1 << 8, 1 << 12, 1 << 16, 1 << 20)
M_HIDDEN = 16
T_EXEC = 4096                 # longest sequence one EXECUTE sample may have (every level)
GATE = 1e-4                   # largest allowed absolute output error (frozen, see QUALIFICATION.md)
MAX_ABS = float(1 << 20)      # largest allowed magnitude of a submitted entry
CHUNK = 4096
GRU_KEYS = ("W_ih", "W_hh", "b_ih", "b_hh", "V", "c")
SRC_KEYS = ("W", "U", "b", "V", "c")


def sig(u):
    return 0.5 * (1.0 + np.tanh(0.5 * u))


# ------------------------------------------------------------------------------------------------ forwards
def relu_run(P, X, trace=False):
    """Source forward, float64. P: dict of SRC_KEYS; X: [n, T, 3]. Returns Y [n, T, 4] (and the states)."""
    X = np.asarray(X, dtype=np.float64)
    W, U, b, V, c = (np.asarray(P[k], np.float64) for k in SRC_KEYS)
    n, T, _ = X.shape
    WT = W.T.copy()
    us = X @ U.T + b
    h = np.zeros((n, W.shape[0]))
    HS = np.empty((n, T, W.shape[0]))
    for t in range(T):
        h = np.maximum(h @ WT + us[:, t], 0.0)
        HS[:, t] = h
    Y = HS @ V.T + c
    return (Y, {"state": HS}) if trace else Y


def gru_run(P, X, trace=False):
    """Candidate forward, float64, exactly the stated equations. P: dict of GRU_KEYS; X: [n, T, 3]."""
    X = np.asarray(X, dtype=np.float64)
    W_ih, W_hh, b_ih, b_hh, V, c = (np.asarray(P[k], np.float64) for k in GRU_KEYS)
    n, T, _ = X.shape
    H = W_hh.shape[1]
    gi = X @ W_ih.T + b_ih
    WT = W_hh.T.copy()
    h = np.zeros((n, H))
    HS = np.empty((n, T, H))
    if trace:
        RS, ZS, NS = np.empty((n, T, H)), np.empty((n, T, H)), np.empty((n, T, H))
    for t in range(T):
        gh = h @ WT + b_hh
        g = gi[:, t]
        rz = sig(g[:, :2 * H] + gh[:, :2 * H])
        r, z = rz[:, :H], rz[:, H:]
        nn = np.tanh(g[:, 2 * H:] + r * gh[:, 2 * H:])
        h = (1.0 - z) * nn + z * h
        HS[:, t] = h
        if trace:
            RS[:, t], ZS[:, t], NS[:, t] = r, z, nn
    Y = HS @ V.T + c
    if trace:
        return Y, {"state": HS, "update_gate": ZS, "reset_gate": RS, "new_gate": NS}
    return Y


def gru_run_loops(P, X):
    """Independent scalar-loop GRU forward (sigmoid as 1/(1+exp(-u))); self-test only."""
    W_ih, W_hh, b_ih, b_hh, V, c = [np.asarray(P[k], np.float64) for k in GRU_KEYS]
    n, T, I = np.asarray(X).shape
    H = W_hh.shape[1]
    Y = np.zeros((n, T, V.shape[0]))
    for s in range(n):
        h = [0.0] * H
        for t in range(T):
            x = X[s][t]
            new = []
            for i in range(H):
                def pre(g, i=i):
                    row = g * H + i
                    return (b_ih[row] + sum(W_ih[row, k] * x[k] for k in range(I)),
                            b_hh[row] + sum(W_hh[row, k] * h[k] for k in range(H)))
                ar, br = pre(0)
                az, bz = pre(1)
                an, bn = pre(2)
                r = 1.0 / (1.0 + np.exp(-(ar + br)))
                z = 1.0 / (1.0 + np.exp(-(az + bz)))
                new.append((1.0 - z) * np.tanh(an + r * bn) + z * h[i])
            h = new
            for o in range(V.shape[0]):
                Y[s, t, o] = c[o] + sum(V[o, k] * h[k] for k in range(H))
    return Y


def relu_run_loops(P, X):
    """Independent scalar-loop source forward; self-test only."""
    W, U, b, V, c = [np.asarray(P[k], np.float64) for k in SRC_KEYS]
    n, T, I = np.asarray(X).shape
    N = W.shape[0]
    Y = np.zeros((n, T, V.shape[0]))
    for s in range(n):
        h = [0.0] * N
        for t in range(T):
            h = [max(0.0, b[i] + sum(U[i, k] * X[s][t][k] for k in range(I)) + sum(W[i, j] * h[j] for j in range(N)))
                 for i in range(N)]
            for o in range(V.shape[0]):
                Y[s, t, o] = c[o] + sum(V[o, k] * h[k] for k in range(N))
    return Y


# ------------------------------------------------------------------------------------------------ input law
LAW_TEXT = ("at every step, x[0] and x[1] are independent fair signs (each -1 or +1 with probability 1/2) and x[2] is "
            "uniform on the 128 odd multiples of 1/128 in (-1, 1) (that is, (2k - 127)/128 for k = 0, ..., 127), "
            "independently of each other, of the other steps and of the other sequences")


def raw_to_codes(raw):
    """uint64 draws -> int8 codes [.., 3]: (x0, x1, 128 * x2)."""
    raw = np.asarray(raw, dtype=np.uint64)
    out = np.empty(raw.shape + (3,), dtype=np.int8)
    out[..., 0] = 2 * (raw & np.uint64(1)).astype(np.int8) - 1
    out[..., 1] = 2 * ((raw >> np.uint64(1)) & np.uint64(1)).astype(np.int8) - 1
    out[..., 2] = (2 * ((raw >> np.uint64(2)) & np.uint64(127)).astype(np.int16) - 127).astype(np.int8)
    return out


def codes_to_inputs(codes):
    x = codes.astype(np.float64)
    x[..., 2] /= 128.0
    return x


class HiddenStream:
    """The hidden sequences, generated chunk by chunk (time-major across the M sequences). Sequence i is the PCG64
    stream of `seed` advanced by i * T_MAX raw draws, so every prefix is reproducible on its own."""

    def __init__(self, seed, M=M_HIDDEN):
        self.gens = []
        for i in range(M):
            bg = np.random.PCG64(int(seed))
            bg.advance(i * T_MAX)
            self.gens.append(bg)
        self.hash = [hashlib.sha256() for _ in range(M)]
        self.t = 0

    def next(self, L):
        codes = np.stack([raw_to_codes(bg.random_raw(L)) for bg in self.gens])      # [M, L, 3]
        for i in range(len(self.gens)):
            self.hash[i].update(np.ascontiguousarray(codes[i]).tobytes())
        self.t += L
        return codes_to_inputs(codes), codes

    def digest(self):
        return hashlib.sha256(b"".join(h.copy().digest() for h in self.hash)).hexdigest()


def hidden_digest(seed, T, M=M_HIDDEN):
    s = HiddenStream(seed, M)
    t = 0
    while t < T:
        L = min(CHUNK, T - t)
        s.next(L)
        t += L
    return s.digest()


def sample_law(rng, n, T):
    """n law sequences of T steps from a numpy Generator (public examples, baselines)."""
    raw = rng.integers(0, 1 << 63, size=(n, T), dtype=np.int64).astype(np.uint64)
    return codes_to_inputs(raw_to_codes(raw))


def check_domain(x):
    """Return an error text, or None when x is an [n, T, 3] array in the input domain with 1 <= T <= T_EXEC."""
    if x.ndim != 3 or x.shape[2] != N_IN or len(x) < 1 or not 1 <= x.shape[1] <= T_EXEC:
        return "inputs must be an array [n, T, 3] of n sequences of T steps, 1 <= T <= %d" % T_EXEC
    if not np.isfinite(x).all():
        return "every input value must be finite"
    if not (np.isin(x[..., 0], (-1.0, 1.0)).all() and np.isin(x[..., 1], (-1.0, 1.0)).all()):
        return "channels 0 and 1 must be -1 or +1 at every step"
    if np.max(np.abs(x[..., 2])) > 1.0:
        return "channel 2 must lie in [-1, 1]"
    return None


# ------------------------------------------------------------------------------------------------ grading
def compare(src, cand, seed, T, M=M_HIDDEN, gate=GATE, keep_blocks=True):
    """Run the source and a candidate GRU together on the first T steps of the M hidden sequences.
    Returns (metrics, digest of the hidden sequences actually used)."""
    W, U, b, Vs, cs = (np.asarray(src[k], np.float64) for k in SRC_KEYS)
    W_ih, W_hh, b_ih, b_hh, Vg, cg = (np.asarray(cand[k], np.float64) for k in GRU_KEYS)
    n, H = W.shape[0], W_hh.shape[1]
    WT, WhT = W.T.copy(), W_hh.T.copy()
    hs, hg = np.zeros((M, n)), np.zeros((M, H))
    stream = HiddenStream(seed, M)
    max_so = np.zeros((M, N_OUT))
    sq_sum = 0.0
    wrong_steps = 0
    first_wrong = None
    prefix = {}
    blocks, block_ends = [], []
    nonfinite = False
    t = 0
    with np.errstate(all="ignore"):
        while t < T:
            L = min(CHUNK - t % CHUNK, T - t)
            if t < CHECKPOINTS[0]:
                L = min(L, CHECKPOINTS[0] - t)
            X, _ = stream.next(L)
            us = X @ U.T + b
            gi = X @ W_ih.T + b_ih
            HS, HG = np.empty((M, L, n)), np.empty((M, L, H))
            for s in range(L):
                hs = np.maximum(hs @ WT + us[:, s], 0.0)
                gh = hg @ WhT + b_hh
                g = gi[:, s]
                rz = sig(g[:, :2 * H] + gh[:, :2 * H])
                nn = np.tanh(g[:, 2 * H:] + rz[:, :H] * gh[:, 2 * H:])
                z = rz[:, H:]
                hg = (1.0 - z) * nn + z * hg
                HS[:, s], HG[:, s] = hs, hg
            Ys = HS @ Vs.T + cs
            Yg = HG @ Vg.T + cg
            err = np.abs(Yg - Ys)
            bad_fin = ~np.isfinite(err)
            if bad_fin.any():
                nonfinite = True
                err = np.where(bad_fin, np.inf, err)
            max_so = np.maximum(max_so, err.max(axis=1))
            fin = np.isfinite(err)
            sq_sum += float(np.sum(np.where(fin, err, 0.0) ** 2))
            stepmax = err.max(axis=2)                     # [M, L]
            badm = stepmax > gate
            wrong_steps += int(badm.sum())
            if first_wrong is None and badm.any():
                first_wrong = int(t + np.nonzero(badm.any(axis=0))[0][0] + 1)
            blocks.append([float(v) for v in stepmax.max(axis=1)])     # one chunk = one block
            t += L
            block_ends.append(t)
            for cp in CHECKPOINTS:
                if cp == t:
                    prefix[str(cp)] = float(max_so.max())
    max_err = float(max_so.max())
    ok = (not nonfinite) and max_err <= gate
    total = M * T
    metrics = {"valid": True, "success": bool(ok), "max_error": max_err, "gate": gate, "steps": int(T),
               "sequences": int(M), "per_output_max_error": [float(v) for v in max_so.max(axis=0)],
               "per_sequence_max_error": [float(v) for v in max_so.max(axis=1)],
               "per_sequence_output_max_error": [[float(v) for v in row] for row in max_so],
               "prefix_max_error": prefix, "first_wrong_step": first_wrong, "wrong_steps": int(wrong_steps),
               "fraction_steps_wrong": wrong_steps / total, "rms_error": float(np.sqrt(sq_sum / (total * N_OUT))) if not nonfinite else None,
               "nonfinite_outputs": bool(nonfinite),
               "score": float(1.0 - wrong_steps / total)}
    if keep_blocks:
        metrics["block_max_error"] = blocks          # [blocks][sequences]: largest error in each block
        metrics["block_end_steps"] = block_ends      # last step of each block (blocks end at 256 and multiples of 4096)
    return metrics, stream.digest()
