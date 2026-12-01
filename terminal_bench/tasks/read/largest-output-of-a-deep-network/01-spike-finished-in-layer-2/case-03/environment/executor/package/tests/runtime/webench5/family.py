"""Forward pass of the read-deep-needle networks (trusted side; shared by the runtime, the generator and the tests).

Network: h_0 = x in [-1, 1]^d, h_k = relu(W_k h_{k-1} + b_k) for k = 1 .. L, y = W_{L+1} h_L + b_{L+1} (one output).
Arrays are named W1, b1, ..., W{L+1}, b{L+1}.
"""
import numpy as np

SAMPLE_CAP = 16
TOL = 1e-6


def depth(a):
    return sum(1 for k in a if k.startswith("W")) - 1


def forward(a, X):
    """Outputs [n] for inputs X [n, d], in float64."""
    h = np.asarray(X, dtype=np.float64)
    L = depth(a)
    for k in range(1, L + 1):
        h = np.maximum(h @ a["W%d" % k].T + a["b%d" % k], 0.0)
    return (h @ a["W%d" % (L + 1)].T + a["b%d" % (L + 1)])[:, 0]
