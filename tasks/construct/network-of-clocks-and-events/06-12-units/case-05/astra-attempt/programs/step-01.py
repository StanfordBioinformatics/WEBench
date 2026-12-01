# WHY: Derive event schedules from the program's modular equations and write
# exact-integer oscillator weights. This does not execute a network.
import json
import numpy as np
from sympy.ntheory.modular import crt

def congruence(residues, moduli):
    r, p = crt(moduli, residues)
    return int(r), int(p)

# A(t): t = 2 (mod 7), t = 10 (mod 11).
a_first, a_period = congruence([2, 10], [7, 11])

# D(t): t = 3 (mod 7), t = 0 (mod 11).
d_first, d_period = congruence([3, 0], [7, 11])

# On the kth A event (k starts at 0), the updated G4 count is 5+k.
g4_first = a_first + 1 + ((-5) % 7) * a_period
g4_period = 7 * a_period

# G4(t-1) occurs at t = g4_first+1 (mod g4_period).
# MAX_C3(t-1) requires t = 9 (mod 12).
# ZERO_C3(t-1) requires t = 10 (mod 12).
e_first, e_period = congruence([g4_first + 1, 9], [g4_period, 12])
b_first, b_period = congruence([g4_first + 1, 10], [g4_period, 12])
assert e_first >= g4_first + 1 and b_first >= g4_first + 1

# Both later gates start at count 2, so their third incoming event fires first.
g5_first = b_first + 1 + ((-3) % 5) * b_period
g5_period = 5 * b_period
g6_first = g5_first + 1 + ((-3) % 5) * g5_period
g6_period = 5 * g5_period

names = ["D", "E", "G5", "G6"]
periods = [d_period, e_period, g5_period, g6_period]
firsts = [d_first, e_first, g5_first, g6_first]
scales = [2, 4, 1, 4]

W = np.zeros((12, 12), dtype=np.float64)
b = np.zeros(12, dtype=np.float64)
V = np.zeros((4, 12), dtype=np.float64)
c = np.array([0, 3, 1, -2], dtype=np.float64)
h0 = np.zeros(12, dtype=np.float64)

# Invariant for each pair (q,z):
# q is an integer in [0,p-1], z = 1 iff q=p-1.
# q' = relu(q+1-p*z), z' = relu(q+3-p-p*z).
for j, (p, first, scale) in enumerate(zip(periods, firsts, scales)):
    assert 0 < first < p
    q, z = 2*j, 2*j+1
    W[q, q] = W[z, q] = 1
    W[q, z] = W[z, z] = -p
    b[q] = 1
    b[z] = 3-p
    h0[q] = p-1-first
    V[j, z] = scale

tensors = dict(W=W, b=b, V=V, c=c, h0=h0)
for array in tensors.values():
    assert array.dtype == np.float64
    assert np.isfinite(array).all()
    assert np.abs(array).max() <= 1e12
np.savez("/work/answer.npz", **tensors)

# Additional independently chosen initialization tests the wraparound mechanism.
near_wrap = np.zeros(12, dtype=np.float64)
at_wrap = np.zeros(12, dtype=np.float64)
for j, p in enumerate(periods):
    near_wrap[2*j] = p-2
    at_wrap[2*j] = p-1
    at_wrap[2*j+1] = 1
np.save("/work/execute_inputs.npy", np.stack([h0, near_wrap, at_wrap]))

design = {
    "names": names, "periods": periods, "firsts": firsts,
    "scales": scales, "baseline": c.tolist(),
    "A": [a_first, a_period], "G4": [g4_first, g4_period],
    "B": [b_first, b_period]
}
with open("/work/design.json", "w") as f:
    json.dump(design, f, indent=2)

print("Construction:")
for name, first, p in zip(names, firsts, periods):
    print(f"  {name}: first event {first}; period {p}")
print("h0:", h0.tolist())
print("Saved /work/answer.npz and three EXECUTE initializations.")
