# WHY: Construct weights analytically from the program's periodic event schedules;
# this block does not execute a network.
import numpy as np
from sympy.ntheory.modular import crt

# Derive schedules using arithmetic on the specification.
a_first = int(crt([11, 6], [5, 3])[0]) + 1
d_first = int(crt([11, 6], [6, 4])[0]) + 1
g4_first = a_first + 1 + 66 * ((-6) % 7)
g4_period = 66 * 7
# G4 is always odd; MAX_C3 requires an even time, so E is identically zero.
assert g4_first % 2 == 1 and g4_period % 2 == 0
# ZERO_C3 requires t == 3 (mod 10); solve 95 + 462*j == 3 (mod 10).
j_first = (((3 - g4_first) // 2) * pow(g4_period // 2, -1, 5)) % 5
b_first = g4_first + g4_period * j_first + 1
b_period = g4_period * 5
g5_first = b_first + b_period * ((-7) % 8) + 1
g5_period = b_period * 8
g6_first = g5_first + g5_period * ((-5) % 7) + 1
g6_period = g5_period * 7

schedules = [(66, d_first), (g5_period, g5_first), (g6_period, g6_first)]
assert schedules == [(66, 29), (18480, 4255), (129360, 41216)]

# Each block stores x and p=1{x=m-1}.
# x' = relu(x + 1 - m*p)
# p' = relu(x + 3 - m - m*p)
# These preserve the counter invariant for all integer x in [0,m-1].
W = np.zeros((6, 6), dtype=np.float64)
b = np.zeros(6, dtype=np.float64)
h0 = np.zeros(6, dtype=np.float64)
for block, (period, first) in enumerate(schedules):
    i = 2 * block
    W[i, i] = W[i+1, i] = 1
    W[i, i+1] = W[i+1, i+1] = -period
    b[i] = 1
    b[i+1] = 3 - period
    h0[i] = period - 1 - first

V = np.zeros((4, 6), dtype=np.float64)
V[1, 5] = 1
V[2, 3] = 5
V[3, 1] = 4
c = np.array([1, 0, 2, 2], dtype=np.float64)

np.savez("/work/answer.npz", W=W, b=b, V=V, c=c, h0=h0)
print("Schedules (period, first event):", schedules)
print("h0:", h0.tolist())
print("Saved /work/answer.npz")
