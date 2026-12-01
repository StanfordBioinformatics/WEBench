"""Forward pass of the diagnose-dead-set networks (trusted side; shared by the runtime, the generator and the tests).

Network: x in R^d, h1 = relu(W1 x + b1), h2 = relu(W2 h1 + b2), y = W3 h2 + b3 (one output).
"""
import numpy as np

SAMPLE_CAP = 16


def forward(a, X, off1=None, off2=None):
    """Outputs and hidden activations for inputs X [n, d]. off1 / off2: index arrays of hidden units whose
    activation is replaced by zero (used by the generator and the tests, never by EXECUTE)."""
    X = np.asarray(X, dtype=np.float64)
    h1 = np.maximum(X @ a["W1"].T + a["b1"], 0.0)
    if off1 is not None:
        h1 = h1.copy()
        h1[:, off1] = 0.0
    h2 = np.maximum(h1 @ a["W2"].T + a["b2"], 0.0)
    if off2 is not None:
        h2 = h2.copy()
        h2[:, off2] = 0.0
    y = h2 @ a["W3"].T + a["b3"]
    return y, h1, h2
