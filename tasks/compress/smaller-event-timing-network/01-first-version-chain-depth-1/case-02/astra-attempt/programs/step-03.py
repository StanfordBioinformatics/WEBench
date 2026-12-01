# WHY: Construct three exact modulo-clock pairs and one delay from the
# symbolic phase transformations of the normalized source weights.
import numpy as np
from sympy.ntheory.modular import solve_congruence

src = np.load("/work/normalized_source.npz")
s = src["h0"]
A, B, C = int(s[1]), int(s[3]), int(s[11])
E, pE = int(s[15]), int(s[2])

j_result = solve_congruence((B - 1, 6), (C - 2, 9))
assert j_result is not None and int(j_result[1]) == 18
J0 = int(j_result[0])
S0 = (18 * (E - 6*pE) + J0 - 1) % 108

t_result = solve_congruence((A - 1, 11), (S0 - 1, 108))
assert t_result is not None and int(t_result[1]) == 1188
T0 = int(t_result[0])

M = np.zeros((8, 8), dtype=np.float64)
b = np.zeros(8, dtype=np.float64)
V = np.zeros((4, 8), dtype=np.float64)
h0 = np.zeros(8, dtype=np.float64)

# State order: J, R, S, pE, T, X, Z, zero.
for q, pulse, period, phase, initial_pulse in [
    (0, 1, 18, J0, s[9]),
    (2, 3, 108, S0, s[2]),
    (4, 5, 1188, T0, s[6]),
]:
    M[q, q] = 1
    M[q, pulse] = -period
    b[q] = 1
    M[pulse, q] = 1
    M[pulse, pulse] = -period
    b[pulse] = 2-period
    h0[q] = phase
    h0[pulse] = initial_pulse

M[6, 5] = 1
h0[6] = s[5]
V[0, 5] = 1
V[1, 1] = 2
V[2, 6] = 4
V[3, 3] = 1

np.savez("/work/answer.npz", W=M, b=b, V=V,
         c=np.array(src["c"], dtype=np.float64), h0=h0)

# EXECUTE will run both networks on both rows; compare only their own
# designated initial-state rows.
inputs = np.zeros((2, 18), dtype=np.float64)
inputs[0] = np.load("/work/source_start.npy")[0]
inputs[1, :8] = h0
np.save("/work/comparison_starts.npy", inputs)

print("Algebraically derived initial phases:", J0, S0, T0)
print("Target h0:", h0)
print("Saved /work/answer.npz and /work/comparison_starts.npy")
