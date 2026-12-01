# WHY: Compile the formal recurrence algebraically and verify coefficient identities
# and activation-domain bounds, without evaluating any network on an input.
import numpy as np

A = np.asarray(W["A"], dtype=np.float64)
B = np.asarray(W["B"], dtype=np.float64)
c = np.asarray(W["c"], dtype=np.float64)
C = np.asarray(W["C"], dtype=np.float64)
d = np.asarray(W["d"], dtype=np.float64)
radius = float(np.asarray(W["radius"])[0])

n = A.shape[0]
alpha = 0.125
decode = 1.0 / (2.0 * alpha)
assert alpha * radius < 2.0

weights = {
    "W": np.block([[A / 2.0, A / 2.0],
                   [-A / 2.0, -A / 2.0]]),
    "U": np.concatenate([alpha * B, alpha * B], axis=1),
    "b": np.concatenate([2.0 + alpha * (c + 1.0),
                         2.0 + alpha * (c - 1.0)]),
    "V": np.concatenate([decode * C, -decode * C], axis=0),
    "o": d.copy(),
    "h0": np.zeros(2 * n, dtype=np.float64),
}

# Check the algebraic maps from encoded state to preactivation and readout.
D = np.concatenate([decode * np.eye(n), -decode * np.eye(n)], axis=0)
expected_recurrent = alpha * (D @ A)
assert np.array_equal(weights["W"][:, :n], expected_recurrent)
assert np.array_equal(weights["W"][:, n:], expected_recurrent)
assert np.array_equal(weights["V"], D @ C)
assert all(a.dtype == np.float64 and np.isfinite(a).all()
           for a in weights.values())

np.savez("/work/answer.npz", **weights)
print("Saved /work/answer.npz")
print("Encoding scale:", alpha, "decoding factor:", decode)
print("Certified triangle argument interval:",
      (2.0 - alpha * radius, 2.0 + alpha * radius))
print("Recurrent and readout coefficient identities: exact in stored float64")
print("NN parameters excluding h0:",
      sum(a.size for name, a in weights.items() if name != "h0"))
print("No network evaluations performed.")
