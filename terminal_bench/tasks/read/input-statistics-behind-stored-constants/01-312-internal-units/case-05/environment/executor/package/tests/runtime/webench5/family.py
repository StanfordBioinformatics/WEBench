"""Networks of the family law_from_constants (trusted side; the solver never sees this file).

x [12] -> z1 = W1 x + b1 -> h = relu(g1 * (z1 - m1) / sqrt(v1) + be1)          (m hidden units)
       -> z2 = W2 h + b2 -> y = g2 * (z2 - m2) / sqrt(v2) + be2                (K outputs)

m1, v1, m2, v2 are the normalisation constants: the exact mean and variance of each entry of z1 and z2
when x is drawn from the Gaussian law N(mu, Sigma) of the instance (see moments.py).
"""
import numpy as np

N_IN = 12                  # input dimension
N_COV = N_IN * (N_IN + 1) // 2   # 78 unknown covariance entries
K_OUT = 96                 # second-layer units = outputs, the same at every level
WIDTH = {1: 312, 2: 117, 3: 78, 4: 48}     # first-layer units: 4, 1.5, 1.0 and 0.615 per unknown covariance entry
TOL_READ = 1e-3            # absolute tolerance on every entry of mu and Sigma
LIMIT = 1e6                # largest magnitude accepted in a submitted array or an input
NET_KEYS = ("W1", "b1", "m1", "v1", "g1", "be1", "W2", "b2", "m2", "v2", "g2", "be2")


def hidden(a, x):
    z1 = np.asarray(x, dtype=np.float64) @ a["W1"].T + a["b1"]
    return np.maximum(a["g1"] * (z1 - a["m1"]) / np.sqrt(a["v1"]) + a["be1"], 0.0)


def outputs_from_hidden(a, h, second=None):
    """second = None for the source network, or {"U", "V", "b"} for a candidate second layer U V h + b."""
    if second is None:
        z2 = h @ a["W2"].T + a["b2"]
    else:
        z2 = (h @ np.asarray(second["V"], dtype=np.float64).T) @ np.asarray(second["U"], dtype=np.float64).T + np.asarray(second["b"], dtype=np.float64)
    return a["g2"] * (z2 - a["m2"]) / np.sqrt(a["v2"]) + a["be2"]


def outputs(a, x, second=None):
    return outputs_from_hidden(a, hidden(a, x), second)


def relative_error(y_candidate, y_source):
    """Sum over inputs and outputs of the squared difference, divided by the sum of squared deviations of the
    source outputs from their per-output mean over the same inputs."""
    num = float(np.sum((y_candidate - y_source) ** 2))
    den = float(np.sum((y_source - y_source.mean(axis=0)) ** 2))
    return num / den
