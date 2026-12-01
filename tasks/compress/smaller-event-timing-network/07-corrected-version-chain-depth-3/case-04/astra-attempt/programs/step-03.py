# WHY: Construct four independent clocks from the normalized source mechanism,
# using CRT and symbolic event-counter timing formulas, without running a network.
import json
import numpy as np
from sympy.ntheory.modular import crt

s = np.load("/work/source_arrays.npz")
n = np.load("/work/normalized_weights.npz")
A, b, h, V = n["W"], n["b"], n["h0"], n["V"]

base_periods = [int(-A[0, 1]), int(-A[3, 4])]
base_phases = [-int(h[0]), -int(h[3])]
coincidence, joint_period = crt(base_periods, base_phases)
L = int(joint_period)
phase = (int(coincidence) + 1) % L
assert 0 < phase < L and h[6] == 0

patterns = [{"name": "u", "period": L, "phase": phase, "source_pulse": 6}]
for name, xidx, pidx, inputidx in [
    ("pd", 7, 8, 6),
    ("pe", 9, 10, 8),
    ("pf", 11, 12, 10),
]:
    k = int(-A[xidx, pidx])
    expected = np.zeros_like(A[xidx])
    expected[xidx], expected[pidx], expected[inputidx] = 1, -k, 1
    assert np.array_equal(A[xidx], expected)
    assert np.array_equal(A[pidx], expected)
    assert b[xidx] == 0 and b[pidx] == 1-k
    z0 = int(h[xidx] - k*h[pidx])
    assert 0 <= z0 < k and h[pidx] == 0
    phase = phase + (k-1-z0)*L + 1
    L *= k
    assert 0 < phase < L
    patterns.append({"name": name, "period": L, "phase": phase, "source_pulse": pidx})

# For each period P:
#   x' = relu(x - P*p + 1)
#   p' = relu(x - P*p + 3-P).
# Its integer invariant is 0 <= x <= P-1, p = relu(x-(P-2)).
At = np.zeros((8, 8), dtype=np.float64)
bt = np.zeros(8, dtype=np.float64)
Vt = np.zeros((4, 8), dtype=np.float64)
ht = np.zeros(8, dtype=np.float64)
for i, pattern in enumerate(patterns):
    P, phase = pattern["period"], pattern["phase"]
    xidx, pidx = 2*i, 2*i+1
    At[xidx, xidx] = At[pidx, xidx] = 1
    At[xidx, pidx] = At[pidx, pidx] = -P
    bt[xidx], bt[pidx] = 1, 3-P
    ht[xidx] = P-1-phase
    Vt[:, pidx] = V[:, pattern["source_pulse"]]

answer = dict(W=At, b=bt, V=Vt, c=s["c"].copy(), h0=ht)
for value in answer.values():
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value)) and np.max(np.abs(value)) <= 1e12
np.savez("/work/answer.npz", **answer)

np.save("/work/source_initial.npy", s["h0"][None, :])
padded = np.zeros((1, 17), dtype=np.float64)
padded[0, :8] = ht
np.save("/work/target_initial.npy", padded)
with open("/work/design.json", "w") as f:
    json.dump(patterns, f, indent=2)

print("Analytically derived clock parameters:", patterns)
print("Target initial state:", ht)
print("Target output matrix:\n", Vt)
print("Wrote /work/answer.npz")
