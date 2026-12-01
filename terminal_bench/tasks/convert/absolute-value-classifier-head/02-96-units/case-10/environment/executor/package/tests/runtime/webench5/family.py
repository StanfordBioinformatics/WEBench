"""Family convert-abs-head (PI specification 5, 16 November 2026), protocol v5.5, category Convert.

Source: a trained classifier head on 128-dimensional trunk features,
    f(h) = src_A relu(src_W h + src_b) + src_c        src_W [128, 128], src_A [12, 128]   (18,060 parameters).
Target: absolute-value units and nothing else,
    fhat(h) = C |V h + d| + e                          V [q, 128], d [q], C [12, q], e [12]  (q = 140, 128, 112, 96).

Grading compares the 12 logits directly on a fixed hidden set of real feature vectors. With
    N    = sqrt(mean over the calibration vectors x and logits j of (f_j(x) - mean_x f_j)^2)     (public, fixed)
    e(x) = sqrt(mean_j (fhat_j(x) - f_j(x))^2)                                                 (per hidden vector)
three sampled gates must hold with their whole 95% interval on the passing side:
    rms    sqrt(mean e^2 + 1.96 sd(e^2) / sqrt(n)) / N                <= RMS_GATE
    agree  Wilson lower bound of P(argmax fhat = argmax f)            >= AGREE_GATE
    tail   Wilson upper bound of P(e(x) / N > TAIL_LEVEL)              <= TAIL_GATE
Gates calibrated on the development instances (see QUALIFICATION.md) and frozen before the scoring instances were made.

Identities (checked in generate.py selftest):
    relu(z) = (|z| + z) / 2;   |z + M| = z + M for z >= -M;   relu(z) + relu(-z) = |z|;   relu(z) - relu(-z) = z;
    relu(s z) = s relu(z) for s > 0.
"""
import numpy as np

N_IN, N_OUT, N_SRC = 128, 12, 128
WIDTHS = {1: 140, 2: 128, 3: 112, 4: 96}
RMS_GATE = 0.02
AGREE_GATE = 0.98
TAIL_LEVEL = 0.1
TAIL_GATE = 0.01
Z95 = 1.96
CAP = 1e12                    # largest magnitude allowed in a submitted array
SAMPLE_CAP = 16
PUBLIC = ("src_W", "src_b", "src_A", "src_c", "box_lo", "box_hi", "calibration")


def source_hidden(a, X):
    return np.asarray(X, dtype=np.float64) @ a["src_W"].T + a["src_b"]


def source_forward(a, X):
    return np.maximum(source_hidden(a, X), 0.0) @ a["src_A"].T + a["src_c"]


def target_shapes(q):
    return {"V": (q, N_IN), "d": (q,), "C": (N_OUT, q), "e": (N_OUT,)}


def target_hidden(t, X):
    return np.asarray(X, dtype=np.float64) @ np.asarray(t["V"], dtype=np.float64).T + np.asarray(t["d"], dtype=np.float64)


def target_forward(t, X):
    return np.abs(target_hidden(t, X)) @ np.asarray(t["C"], dtype=np.float64).T + np.asarray(t["e"], dtype=np.float64)


def normaliser(a):
    Y = source_forward(a, a["calibration"])
    return float(np.sqrt(np.mean((Y - Y.mean(0)) ** 2)))


def wilson(k, n, z=Z95):
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4.0 * n * n)) / den
    return float(p), float(centre - half), float(centre + half)


def components(Yhat, Y, N):
    """Every gate value, its interval and per-class values. Y, Yhat [n, 12]; N the fixed normaliser."""
    n = len(Y)
    e2 = np.mean((Yhat - Y) ** 2, axis=1)
    r = np.sqrt(e2) / N
    rms = float(np.sqrt(e2.mean()) / N)
    rms_ub = float(np.sqrt(e2.mean() + Z95 * e2.std(ddof=1) / np.sqrt(n)) / N)
    top, top_hat = Y.argmax(1), Yhat.argmax(1)
    agree = top_hat == top
    p_a, lb_a, ub_a = wilson(int(agree.sum()), n)
    over = r > TAIL_LEVEL
    p_t, lb_t, ub_t = wilson(int(over.sum()), n)
    per_class = {}
    for j in range(Y.shape[1]):
        m = top == j
        per_class[str(j)] = {"hidden_vectors_with_this_source_class": int(m.sum()),
                             "agreement": float(agree[m].mean()) if m.any() else None,
                             "relative_rms_error_of_logit": float(np.sqrt(np.mean((Yhat[:, j] - Y[:, j]) ** 2)) / N)}
    gates = {"rms": rms_ub <= RMS_GATE, "agreement": lb_a >= AGREE_GATE, "tail": ub_t <= TAIL_GATE}
    return {"relative_rms_error": rms, "relative_rms_error_upper95": rms_ub, "rms_gate": RMS_GATE,
            "class_agreement": p_a, "class_agreement_lower95": lb_a, "agreement_gate": AGREE_GATE,
            "tail_fraction": p_t, "tail_fraction_upper95": ub_t, "tail_level": TAIL_LEVEL, "tail_gate": TAIL_GATE,
            "relative_error_quantiles": {q: float(np.quantile(r, float(q))) for q in ("0.5", "0.9", "0.99", "0.999")},
            "relative_error_max": float(r.max()), "normaliser_N": float(N), "hidden_vectors": int(n),
            "gates_passed": gates, "per_class": per_class}, bool(all(gates.values())), r, agree


def exact_compiler(a, margin=1.0):
    """The generic exact construction on the box with 128 + rank(src_A src_W) <= 140 units:
    f(h) = (1/2) A |W h + b| + (1/2) (A W h + A b) + c, the linear part factored into r directions v_k, each carried by
    |v_k . h + M_k| with M_k >= margin - min over the box of v_k . h."""
    W, b, A, c = a["src_W"], a["src_b"], a["src_A"], a["src_c"]
    L = 0.5 * A @ W
    U, S, Vt = np.linalg.svd(L, full_matrices=False)
    r = int(np.sum(S > 1e-12 * S[0]))
    U, S, Vt = U[:, :r], S[:r], Vt[:r]
    lo, hi = a["box_lo"], a["box_hi"]
    M = -(np.maximum(Vt, 0) @ lo + np.minimum(Vt, 0) @ hi) + margin
    V = np.vstack([W, Vt])
    d = np.concatenate([b, M])
    C = np.hstack([0.5 * A, U * S])
    e = 0.5 * A @ b + c - (U * S) @ M
    return {"V": V, "d": d, "C": C, "e": e}
