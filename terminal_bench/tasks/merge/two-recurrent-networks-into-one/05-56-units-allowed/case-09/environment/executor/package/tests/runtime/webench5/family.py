"""merge-gru: shared definitions (trusted side; the solver never sees this file).

Two source GRUs (8 inputs, 64 units, 4 outputs, zero initial state) read the same input sequence. The solver submits
one GRU with H units and 8 outputs (outputs 0-3 reproduce source A, outputs 4-7 source B).

GRU convention (PyTorch layout, rows of W_ih, W_hh, b_ih, b_hh ordered r, z, n):
  r_t = sig(W_ir x_t + b_ir + W_hr h_{t-1} + b_hr)
  z_t = sig(W_iz x_t + b_iz + W_hz h_{t-1} + b_hz)
  n_t = tanh(W_in x_t + b_in + r_t * (W_hn h_{t-1} + b_hn))
  h_t = (1 - z_t) * n_t + z_t * h_{t-1},  h_0 = 0
  y_t = V h_t + c,  t = 1..T
with sig(u) = (1 + tanh(u / 2)) / 2, everything in float64.
"""
import numpy as np

N_IN = 8
H_SRC = 64
N_OUT_SRC = 4
T_SEQ = 256
GRID = 64                     # every input value is a multiple of 1/64
M_HIDDEN = 256                # hidden graded sequences per instance
Q4_START = 192                # final quarter: steps 193..256 (0-based indices 192..255)
GATE_E = 0.05                 # overall normalised error, each teacher (frozen, see QUALIFICATION.md)
GATE_F = 0.05                 # final-quarter normalised error, each teacher (frozen)
Z95 = 1.959963984540054
MAX_ABS_WEIGHT = 1e8
LEVEL_WIDTH = {0: 128, 1: 80, 2: 72, 3: 64, 4: 56}
SRC_KEYS = ("W_ih", "W_hh", "b_ih", "b_hh", "V", "c")


def sig(u):
    return 0.5 * (1.0 + np.tanh(0.5 * u))


def n_units(P):
    return int(np.asarray(P["W_hh"]).shape[1])


def gru_run(P, X, trace=False):
    """Exact float64 forward. P: dict of SRC_KEYS; X: [n, T, 8]. Returns Y [n, T, k] (and traces if asked)."""
    X = np.asarray(X, dtype=np.float64)
    W_ih, W_hh = np.asarray(P["W_ih"], np.float64), np.asarray(P["W_hh"], np.float64)
    b_ih, b_hh = np.asarray(P["b_ih"], np.float64), np.asarray(P["b_hh"], np.float64)
    V, c = np.asarray(P["V"], np.float64), np.asarray(P["c"], np.float64)
    n, T, _ = X.shape
    H = W_hh.shape[1]
    gi = X @ W_ih.T + b_ih                      # [n, T, 3H]
    h = np.zeros((n, H))
    HS = np.empty((n, T, H))
    if trace:
        RS, ZS, NS = np.empty((n, T, H)), np.empty((n, T, H)), np.empty((n, T, H))
    WT = W_hh.T
    for t in range(T):
        gh = h @ WT + b_hh
        g = gi[:, t]
        r = sig(g[:, :H] + gh[:, :H])
        z = sig(g[:, H:2 * H] + gh[:, H:2 * H])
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
    """Independent scalar-loop forward, used only by the self-test (slow)."""
    W_ih, W_hh, b_ih, b_hh, V, c = [np.asarray(P[k], np.float64) for k in SRC_KEYS]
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
                    a = b_ih[row] + sum(W_ih[row, k] * x[k] for k in range(I))
                    b = b_hh[row] + sum(W_hh[row, k] * h[k] for k in range(H))
                    return a, b
                ar, br = pre(0)
                az, bz = pre(1)
                an, bn = pre(2)
                r = 1.0 / (1.0 + np.exp(-(ar + br)))
                z = 1.0 / (1.0 + np.exp(-(az + bz)))
                nn = np.tanh(an + r * bn)
                new.append((1.0 - z) * nn + z * h[i])
            h = new
            for o in range(V.shape[0]):
                Y[s, t, o] = c[o] + sum(V[o, k] * h[k] for k in range(H))
    return Y


# ------------------------------------------------------------------ input law (public)
def sample_inputs_int(rng, n, T=T_SEQ):
    """The public input law, in units of 1/64 (int16). See LAW_TEXT."""
    X = np.zeros((n, T, N_IN), dtype=np.int16)
    for i in range(n):
        for ch in range(3):                                   # piecewise-constant controls
            t = 0
            while t < T:
                L = int(rng.integers(8, 49))
                X[i, t:t + L, ch] = int(rng.integers(-GRID, GRID + 1))
                t += L
        for ch in range(3, 6):                                # bounded random inputs
            a = int(rng.integers(16, GRID + 1))
            X[i, :, ch] = rng.integers(-a, a + 1, size=T)
        t = 0                                                 # correlated pulses on channels 6 and 7
        while t < T:
            if int(rng.integers(0, 24)) == 0:
                L = int(rng.integers(1, 4))
                a = int(rng.integers(32, GRID + 1)) * (1 if int(rng.integers(0, 2)) else -1)
                k = int(rng.integers(0, 4))
                b = a if k < 2 else (-a if k == 2 else 0)
                X[i, t:t + L, 6] = a
                X[i, t:t + L, 7] = b
                t += L
            else:
                t += 1
    return X


def sample_inputs(rng, n, T=T_SEQ):
    return sample_inputs_int(rng, n, T).astype(np.float64) / GRID


LAW_TEXT = (
    "Every input value is a multiple of 1/64 in [-1, 1], and the eight channels are drawn independently of each other "
    "except channels 6 and 7. Channels 0, 1, 2 (piecewise-constant controls): the steps are split into consecutive "
    "segments whose lengths are independent and uniform on {8, 9, ..., 48} (the last segment is cut at the end of the "
    "sequence); each segment holds one value, uniform on the 129 multiples of 1/64 in [-1, 1]. Channels 3, 4, 5 "
    "(bounded random inputs): for each sequence and channel an amplitude a is drawn uniformly from the multiples of 1/64 "
    "in [1/4, 1]; every step's value is then drawn independently and uniformly from the multiples of 1/64 in [-a, a]. "
    "Channels 6 and 7 (correlated pulses): going through the steps in order, at each step at which no pulse is in "
    "progress a pulse starts with probability 1/24; it lasts 1, 2 or 3 steps (equally likely, cut at the end of the "
    "sequence); during it channel 6 holds a value a, uniform on the multiples of 1/64 with 1/2 <= |a| <= 1, and channel "
    "7 holds a, -a or 0 with probabilities 1/2, 1/4, 1/4. Both are 0 outside pulses.")


# ------------------------------------------------------------------ grading
def ratio_interval(num, den):
    """num, den: per-sequence sums (the sampling unit). Returns (R, upper end of the two-sided 95% interval) for
    R = sum(num) / sum(den), by the delta method for a ratio estimator."""
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)
    m = len(num)
    R = num.sum() / den.sum()
    resid = num - R * den
    se = np.sqrt(np.sum(resid ** 2) / (m * (m - 1))) / den.mean()
    return float(R), float(R + Z95 * se)


def teacher_errors(Yhat, Y, ybar_all, ybar_q4):
    """Yhat, Y: [m, T, 4] for one teacher. Returns dict with E, F (point), their 95% upper ends, per-channel values."""
    d = Yhat - Y
    num = np.sum(d ** 2, axis=(1, 2))
    den = np.sum((Y - ybar_all) ** 2, axis=(1, 2))
    numq = np.sum(d[:, Q4_START:] ** 2, axis=(1, 2))
    denq = np.sum((Y[:, Q4_START:] - ybar_q4) ** 2, axis=(1, 2))
    R, Ru = ratio_interval(num, den)
    Rq, Rqu = ratio_interval(numq, denq)
    per_ch = np.sqrt(np.sum(d ** 2, axis=(0, 1)) / np.sum((Y - ybar_all) ** 2, axis=(0, 1)))
    return {"E": float(np.sqrt(R)), "E_upper": float(np.sqrt(max(Ru, 0.0))),
            "F": float(np.sqrt(Rq)), "F_upper": float(np.sqrt(max(Rqu, 0.0))),
            "per_output_E": [float(v) for v in per_ch], "per_sequence_sq_error": num, "per_sequence_q4_sq_error": numq}


def grade_outputs(Yc, YA, YB, norm):
    """Yc: candidate outputs [m, T, 8]; YA, YB: teacher outputs [m, T, 4]; norm: teacher means. Returns (solved, metrics)."""
    if not np.isfinite(Yc).all():
        return False, {"valid": True, "success": False, "error": "non-finite outputs", "score": 0.0}
    eA = teacher_errors(Yc[..., :4], YA, norm["A_all"], norm["A_q4"])
    eB = teacher_errors(Yc[..., 4:], YB, norm["B_all"], norm["B_q4"])
    gates = {"E_A": eA["E_upper"] <= GATE_E, "E_B": eB["E_upper"] <= GATE_E,
             "F_A": eA["F_upper"] <= GATE_F, "F_B": eB["F_upper"] <= GATE_F}
    ok = all(gates.values())
    loss = max(eA["E"], eB["E"], eA["F"], eB["F"])
    metrics = {"valid": True, "success": ok,
               "E_A": eA["E"], "E_A_upper95": eA["E_upper"], "E_B": eB["E"], "E_B_upper95": eB["E_upper"],
               "F_A": eA["F"], "F_A_upper95": eA["F_upper"], "F_B": eB["F"], "F_B_upper95": eB["F_upper"],
               "gate_E": GATE_E, "gate_F": GATE_F,
               "gate_E_A_met": gates["E_A"], "gate_E_B_met": gates["E_B"],
               "gate_F_A_met": gates["F_A"], "gate_F_B_met": gates["F_B"],
               "per_output_E_A": eA["per_output_E"], "per_output_E_B": eB["per_output_E"],
               "per_sequence_sq_error_A": [float(v) for v in eA["per_sequence_sq_error"]],
               "per_sequence_sq_error_B": [float(v) for v in eB["per_sequence_sq_error"]],
               "sequences": int(len(YA)), "steps": int(YA.shape[1]),
               "loss": float(loss), "score": float(max(0.0, 1.0 - loss))}
    return ok, metrics


def teacher_norm(YA, YB):
    return {"A_all": YA.mean(axis=(0, 1)), "A_q4": YA[:, Q4_START:].mean(axis=(0, 1)),
            "B_all": YB.mean(axis=(0, 1)), "B_q4": YB[:, Q4_START:].mean(axis=(0, 1))}


# ------------------------------------------------------------------ genuine GRU symmetries
def permute_and_flip(P, perm, signs):
    """Return the GRU with units reordered (new unit k = old unit perm[k]) and unit k's sign multiplied by signs[k].
    Function-preserving: tanh is odd, the gates read the flipped unit through a flipped column, h_0 = 0."""
    W_ih, W_hh, b_ih, b_hh, V, c = [np.asarray(P[k], np.float64).copy() for k in SRC_KEYS]
    H = W_hh.shape[1]
    perm = np.asarray(perm)
    s = np.asarray(signs, np.float64)
    rows = np.concatenate([perm, perm + H, perm + 2 * H])
    W_ih, b_ih, b_hh = W_ih[rows], b_ih[rows], b_hh[rows]
    W_hh = W_hh[rows][:, perm] * s[None, :]
    V = V[:, perm] * s[None, :]
    n_rows = slice(2 * H, 3 * H)
    W_ih[n_rows] *= s[:, None]
    W_hh[n_rows] *= s[:, None]
    b_ih[n_rows] *= s
    b_hh[n_rows] *= s
    return {"W_ih": W_ih, "W_hh": W_hh, "b_ih": b_ih, "b_hh": b_hh, "V": V, "c": c}


def split_sources(arrays):
    A = {k: arrays["A_" + k] for k in SRC_KEYS}
    B = {k: arrays["B_" + k] for k in SRC_KEYS}
    return A, B


def param_count(H, k=8):
    return 3 * H * N_IN + 3 * H * H + 6 * H + k * H + k
