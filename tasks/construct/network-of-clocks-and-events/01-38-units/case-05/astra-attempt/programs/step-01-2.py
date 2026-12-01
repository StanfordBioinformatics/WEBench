# WHY: Construct the recurrent network analytically, without running it.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
W = np.zeros((38, 38), dtype=np.float64)
b = np.zeros(38, dtype=np.float64)
V = np.zeros((4, 38), dtype=np.float64)
c = np.array([0, 3, 1, -2], dtype=np.float64)
h0 = np.zeros(38, dtype=np.float64)

# Ordinary counters: residue, MAX, ZERO.
for x, maximum, zero, m, start in [
    (0, 1, 2, 7, 5),
    (3, 4, 5, 11, 1),
    (6, 7, 8, 12, 3),
]:
    W[x, x], W[x, maximum], b[x] = 1, -m, 1
    W[maximum, x], W[maximum, maximum], b[maximum] = 1, -m, 3-m
    W[zero, x], W[zero, maximum] = -1, m
    h0[x] = start
    h0[maximum] = int(start == m-1)
    h0[zero] = int(start == 0)

A, S4, G4, B, S5, G5, S6, G6, D, E = range(9, 19)

# Delayed Boolean conjunctions.
for dst, left, right in [(A, 1, 4), (B, G4, 8), (D, 2, 5), (E, G4, 7)]:
    W[dst, left] = W[dst, right] = 1
    b[dst] = -1

# Event counters: residue = s-m*g; g is the wrap pulse.
for s, g, source, m, start in [
    (S4, G4, A, 7, 4),
    (S5, G5, B, 5, 2),
    (S6, G6, G5, 5, 2),
]:
    for dst in (s, g):
        W[dst, s], W[dst, source], W[dst, g] = 1, 1, -m
    b[g] = -(m-1)
    h0[s] = start

V[0, D], V[1, E], V[2, G5], V[3, G6] = 2, 4, 1, 4
np.savez("/work/answer.npz", W=W, b=b, V=V, c=c, h0=h0)
np.save("/work/initial.npy", h0[None, :])
print("Created /work/answer.npz and /work/initial.npy.")
