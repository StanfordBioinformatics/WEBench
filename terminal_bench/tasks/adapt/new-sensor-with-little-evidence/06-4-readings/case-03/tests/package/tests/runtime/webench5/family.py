"""adapt-shift-evidence: definitions shared by the runtime, the generator, the baselines and the witness (numpy only).

Source network (8-class classifier of 12-dimensional sensor readings x):
    z = P (x - mu);  h1 = tanh(W1 z + b1);  h2 = tanh(W2 h1 + b2);  y = W3 h2 + b3;  class = argmax y
mu is the mean of the network's training readings and P = C^(-1/2), the symmetric positive-definite inverse square
root of their covariance C (divisor n). The auxiliary network (levels 3 and 4) has the same form, widths 48 and 32
and 3 outputs; it was trained on readings of the new sensor for a 3-way labelling that is independent of the classes.

Sensor change (hidden): x' = A x + beta, A block-diagonal on six coordinate pairs ("planes"): on pair b,
A_b = g_b R(theta_b), R(t) = [[cos t, -sin t], [sin t, cos t]], |theta_b| <= 4 pi / 9, g_b in [e^-0.4, e^0.4],
|beta_i| <= 1.5.

Gate (paired accuracy gap on the hidden deployment set, 95% interval rule): d_i = o_i - c_i with o_i = 1 when the
source is right on the original reading x_i and c_i = 1 when the candidate is right on the new-sensor reading x'_i;
gap = mean(d); the interval is gap +- Z95 * sd(d) / sqrt(n) (sd with divisor n - 1); pass iff its upper end <= MARGIN.
"""
import numpy as np

D = 12
N_PLANES = 6
N_CLASS = 8
N_GROUP = 3
H1, H2 = 32, 64          # source hidden widths
AH1, AH2 = 48, 32        # auxiliary hidden widths
NET = ("mu", "P", "W1", "b1", "W2", "b2", "W3", "b3")
SHAPES = {"mu": (D,), "P": (D, D), "W1": (H1, D), "b1": (H1,), "W2": (H2, H1), "b2": (H2,),
          "W3": (N_CLASS, H2), "b3": (N_CLASS,)}
AUX_SHAPES = {"aux_mu": (D,), "aux_P": (D, D), "aux_W1": (AH1, D), "aux_b1": (AH1,), "aux_W2": (AH2, AH1),
              "aux_b2": (AH2,), "aux_W3": (N_GROUP, AH2), "aux_b3": (N_GROUP,)}

# the axis: supplied evidence per level (the same network, shift and hidden set at every level)
# levels 5-7 (round 3, ladder adapt-shift-readings): the first 8, 4, 2 readings and no auxiliary network
N_DEPLOY = {1: 64, 2: 16, 3: 4, 4: 0, 5: 8, 6: 4, 7: 2}
HAS_AUX = {1: False, 2: False, 3: True, 4: True, 5: False, 6: False, 7: False}

# the stated shift family
THETA_MAX = 4.0 * np.pi / 9.0          # 80 degrees
LOG_GAIN_MAX = 0.4
BETA_MAX = 1.5

# grading (frozen on development material before the scoring instances were drawn; see QUALIFICATION.md)
N_HIDDEN = 10_000
MARGIN = 0.05
Z95 = 1.959963984540054
CAND_MAX = 1e6          # largest entry magnitude accepted in a submitted network
INPUT_MAX = 1e3         # largest coordinate magnitude accepted by EXECUTE


def forward(net, x, prefix=""):
    """Logits of a network of the stated form; x is [n, 12]."""
    g = lambda k: np.asarray(net[prefix + k], dtype=np.float64)
    z = (np.asarray(x, dtype=np.float64) - g("mu")) @ g("P").T
    h1 = np.tanh(z @ g("W1").T + g("b1"))
    h2 = np.tanh(h1 @ g("W2").T + g("b2"))
    return h2 @ g("W3").T + g("b3")


def rot2(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


def shift_matrix(planes, theta, gain):
    A = np.zeros((D, D))
    for b, (i, j) in enumerate(np.asarray(planes, dtype=int)):
        A[np.ix_([i, j], [i, j])] = gain[b] * rot2(theta[b])
    return A


def apply_shift(A, beta, x):
    return np.asarray(x, dtype=np.float64) @ np.asarray(A).T + np.asarray(beta)


def fold(src, A, beta):
    """The source composed with the inverse of x' = A x + beta: the same network on new-sensor readings."""
    out = {k: np.array(src[k], dtype=np.float64) for k in NET}
    out["mu"] = np.asarray(A) @ out["mu"] + np.asarray(beta)
    out["P"] = out["P"] @ np.linalg.inv(A)
    return out


def paired_gap(oracle_correct, cand_correct):
    d = np.asarray(oracle_correct, dtype=np.float64) - np.asarray(cand_correct, dtype=np.float64)
    n = len(d)
    gap = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    half = Z95 * sd / np.sqrt(n)
    return gap, gap - half, gap + half


class Grader:
    """The hidden deployment set of one instance: x0 (original-sensor readings, float32 as stored), y (classes),
    the change (A, beta) and the source. x' = A x0 + beta is computed in float64."""

    def __init__(self, src, A, beta, x0, y, margin=MARGIN):
        self.src = {k: np.asarray(src[k], dtype=np.float64) for k in NET}
        self.A, self.beta = np.asarray(A, dtype=np.float64), np.asarray(beta, dtype=np.float64)
        self.x0 = np.asarray(x0).astype(np.float64)
        self.y = np.asarray(y).astype(np.int64)
        self.xp = apply_shift(self.A, self.beta, self.x0)
        self.oracle_pred = forward(self.src, self.x0).argmax(1)
        self.oracle_ok = self.oracle_pred == self.y
        self.margin = margin

    def predictions(self, cand):
        return forward(cand, self.xp).argmax(1)

    def __call__(self, cand):
        pred = self.predictions(cand)
        ok = pred == self.y
        gap, lo, hi = paired_gap(self.oracle_ok, ok)
        success = bool(hi <= self.margin)
        per_class = {}
        for c in range(N_CLASS):
            sel = self.y == c
            per_class[str(c)] = {"cases": int(sel.sum()), "oracle_accuracy": float(self.oracle_ok[sel].mean()),
                                 "accuracy": float(ok[sel].mean())}
        return success, {
            "valid": True, "success": success, "gap": gap, "gap_lower": lo, "gap_upper": hi, "margin": self.margin,
            "oracle_accuracy": float(self.oracle_ok.mean()), "accuracy": float(ok.mean()),
            "cases": int(len(ok)), "both_right": int(np.sum(self.oracle_ok & ok)),
            "oracle_only_right": int(np.sum(self.oracle_ok & ~ok)), "candidate_only_right": int(np.sum(~self.oracle_ok & ok)),
            "both_wrong": int(np.sum(~self.oracle_ok & ~ok)),
            "same_prediction_as_oracle": float(np.mean(pred == self.oracle_pred)),
            "per_class": per_class, "score": float(ok.mean())}


def network_errors(arrays):
    errors = []
    for k in NET:
        a = np.asarray(arrays[k])
        if not np.isfinite(a).all():
            errors.append("%s is not finite" % k)
        elif a.size and np.max(np.abs(a)) > CAND_MAX:
            errors.append("%s has an entry with magnitude above %g" % (k, CAND_MAX))
    return errors
