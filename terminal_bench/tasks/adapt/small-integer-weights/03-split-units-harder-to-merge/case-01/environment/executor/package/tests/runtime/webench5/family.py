"""adapt-integer-gauge: shared arithmetic (trusted side; the solver never sees this file).

Source:     h1 = relu(W1 x + b1), h2 = relu(W2 h1 + b2), y = W3 h2 + b3            (float64)
Candidate:  N(x) = A3 relu(A2 relu(A1 x + a1) + a2) + a3, all entries integers; compared as out_scale * N(x).
Inputs live on the grid {k / GRID_DEN : k integer, |k| <= GRID_DEN * GRID_MAX}, so GRID_DEN * N(x) is an integer
and is computed here in int64 without rounding.
"""
import numpy as np

GRID_DEN = 4
GRID_MAX = 4
TOL = 1e-6
NAMES = ("A1", "a1", "A2", "a2", "A3", "a3")


def source_forward(a, X):
    X = np.asarray(X, dtype=np.float64)
    h1 = np.maximum(X @ a["W1"].T + a["b1"], 0.0)
    h2 = np.maximum(h1 @ a["W2"].T + a["b2"], 0.0)
    return h2 @ a["W3"].T + a["b3"]


def integer_errors(c, bound):
    """Format errors of a candidate: every entry must be an integer (stored as float64) of magnitude <= bound."""
    errors = []
    for name in NAMES:
        v = np.asarray(c[name], dtype=np.float64)
        if not np.isfinite(v).all():
            errors.append("%s is not finite" % name)
        elif not np.all(v == np.round(v)):
            errors.append("%s has %d entries that are not integers" % (name, int(np.sum(v != np.round(v)))))
        elif np.max(np.abs(v), initial=0.0) > bound:
            errors.append("%s has %d entries with magnitude above %d" % (name, int(np.sum(np.abs(v) > bound)), bound))
    return errors


def integer_forward(c, K):
    """Exact. K: int array [n, d] holding GRID_DEN * x. Returns int64 [n, outputs] equal to GRID_DEN * N(x)."""
    A1, a1, A2, a2, A3, a3 = (np.asarray(c[k], dtype=np.float64).astype(np.int64) for k in NAMES)
    K = np.asarray(K, dtype=np.int64)
    big = int(max(np.max(np.abs(v), initial=0) for v in (A1, a1, A2, a2, A3, a3)))
    z = int(np.max(np.abs(K), initial=0))
    for width in (A1.shape[1], A2.shape[1], A3.shape[1]):      # worst-case magnitude, in Python integers
        z = big * (width * z + GRID_DEN)
    if z >= 2 ** 62:
        raise ValueError("candidate too large for exact int64 evaluation")
    h1 = np.maximum(K @ A1.T + GRID_DEN * a1, 0)
    h2 = np.maximum(h1 @ A2.T + GRID_DEN * a2, 0)
    return h2 @ A3.T + GRID_DEN * a3


def on_grid(X):
    X = np.asarray(X, dtype=np.float64)
    return bool(np.all(X * GRID_DEN == np.round(X * GRID_DEN)) and np.max(np.abs(X), initial=0.0) <= GRID_MAX)
