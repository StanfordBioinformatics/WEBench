"""repair-twin: shared arithmetic (trusted side; the solver never sees this file).

Network: y = W2 relu(W1 x + b1) + b2, one output. Every stored number of the original network is a small integer
times a power of two and the hidden inputs lie on the grid {k / GRID_DEN}, so the original outputs are exact in
float64 in any order of summation.
"""
import numpy as np

GRID_DEN = 8
GRID_MAX = 2
TOL = 1e-6
ENTRY_LIMIT = 1e6
INPUT_LIMIT = 64.0


def forward(W1, b1, W2, b2, X):
    X = np.asarray(X, dtype=np.float64)
    return np.maximum(X @ W1.T + b1, 0.0) @ W2.T + b2


def changed_units(W1, b1, given_W1, given_b1):
    """Indices of hidden units whose incoming row or bias differs from the given arrays in any entry."""
    return np.nonzero(np.any(W1 != given_W1, axis=1) | (b1 != given_b1))[0]
