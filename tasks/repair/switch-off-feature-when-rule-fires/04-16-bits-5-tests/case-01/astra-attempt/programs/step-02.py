# WHY: Construct the repair analytically, certify predicate integrality, and bound
# the selected feature over the entire Boolean cube without running a network.
import numpy as np
from functools import reduce
from math import gcd, ceil

s = np.load("/work/supplied.npz")
A, a = s["source_W1"], s["source_b1"]
B, b = s["source_W2"], s["source_b2"]
P, t = s["predicate_weights"], s["thresholds"]
selector = s["selector"]
assert np.count_nonzero(selector) == 1 and np.max(selector) == 1
j = int(np.argmax(selector))
assert np.all(t == np.round(t))

# Every hidden1 coordinate lies on a lattice with this step size.
# ReLU preserves this lattice, including at zero.
lattice = []
for k in range(16):
    coeff = np.r_[A[:, k], a[k]]
    assert np.all(2 * coeff == np.round(2 * coeff))
    lattice.append(reduce(gcd, [abs(int(v)) for v in 2 * coeff]) / 2)
lattice = np.array(lattice)
scaled_P = lattice[:, None] * P
assert np.all(scaled_P == np.round(scaled_P))
print("hidden1 lattice steps:", lattice)
print("Certified: all predicate scores and thresholds are integers.")

# Interval upper bounds, not activations at any individual input.
u1 = np.maximum(a + np.maximum(A, 0).sum(axis=0), 0)
u2 = np.maximum(b + (u1[:, None] * np.maximum(B, 0)).sum(axis=0), 0)
M = float(max(1, ceil(float(u2[j]))))
print("Selected feature index:", j)
print("Hidden1 interval upper bounds:", u1)
print("Selected hidden2 upper bound:", u2[j], "gate constant:", M)

out = {
    "W1": A.copy(), "b1": a.copy(),
    "W2": np.zeros((16, 22)), "b2": np.zeros(22),
    "W3": np.zeros((22, 17)), "b3": np.zeros(17),
    "W4": np.zeros((17, 17)), "b4": np.zeros(17),
    "W5": np.zeros((17, 12)), "b5": np.zeros(12),
    "W6": s["source_head"].copy(), "b6": s["source_bias"].copy(),
}

# Layer 2: source hidden2 and paired integer-threshold hinges.
out["W2"][:, :12] = B
out["b2"][:12] = b
for k in range(5):
    out["W2"][:, 12 + 2*k] = P[:, k]
    out["W2"][:, 13 + 2*k] = P[:, k]
    out["b2"][12 + 2*k] = 1 - t[k]
    out["b2"][13 + 2*k] = -t[k]

# Layer 3: preserve hidden2; extract predicate bits.
out["W3"][:12, :12] = np.eye(12)
for k in range(5):
    out["W3"][12 + 2*k, 12 + k] = 1
    out["W3"][13 + 2*k, 12 + k] = -1

# Layer 4: preserve hidden2; hinges of the predicate count q.
out["W4"][:12, :12] = np.eye(12)
out["W4"][12:, 12:] = 1
out["b4"][12:] = -np.arange(5, dtype=np.float64)

# For integer q in [0,5], these hinge coefficients give q modulo 2.
parity_coeff = np.array([1., -2., 2., -2., 2.])
parity_table = [
    sum(parity_coeff[k] * max(q-k, 0) for k in range(5))
    for q in range(6)
]
assert parity_table == [0., 1., 0., 1., 0., 1.]
print("Scalar parity identity:", parity_table)

# Layer 5: only the selected coordinate is conditionally suppressed.
out["W5"][:12, :12] = np.eye(12)
out["W5"][12:, j] = -M * parity_coeff

assert all(v.dtype == np.float64 for v in out.values())
assert all(np.all(np.isfinite(v)) for v in out.values())
assert sum(v.size for v in out.values()) == 1585
np.savez("/work/answer.npz", **out)
np.savez("/work/analytic_certificate.npz",
         lattice=lattice, hidden1_upper=u1, hidden2_upper=u2,
         selected=np.array(j), gate_constant=np.array(M),
         parity_coeff=parity_coeff)
print("Saved /work/answer.npz. No network forwards performed.")
