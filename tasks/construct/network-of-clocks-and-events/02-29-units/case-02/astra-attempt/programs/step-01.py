# WHY: Write weights directly from the modular-counter construction, without running a network.
import numpy as np

W = np.zeros((29, 29), dtype=np.float64)
b = np.zeros(29, dtype=np.float64)
V = np.zeros((4, 29), dtype=np.float64)
c = np.array([1, 3, 3, 1], dtype=np.float64)
h0 = np.zeros(29, dtype=np.float64)

# Ordinary counter block: (x, MAX, ZERO).
# x' = x + 1 - m*MAX
# MAX' = relu(x + 1 - m*MAX - (m-2))
# ZERO' = MAX
for start, modulus, initial in [(0, 8, 6), (3, 11, 3), (6, 9, 3)]:
    x, mx, zero = start, start + 1, start + 2
    W[x, x], W[x, mx], b[x] = 1, -modulus, 1
    W[mx, x], W[mx, mx], b[mx] = 1, -modulus, 3 - modulus
    W[zero, mx] = 1
    h0[x] = initial
    h0[mx] = int(initial == modulus - 1)
    h0[zero] = int(initial == 0)

# Delayed Boolean conjunctions.
# A=9, B=12, D=17, E=18.
for dest, left, right in [(9, 2, 4), (12, 11, 7),
                           (17, 1, 5), (18, 11, 8)]:
    W[dest, left] = 1
    W[dest, right] = 1
    b[dest] = -1

# Event-counter blocks: (p, overflow pulse).
# Their modulo residue is p - modulus*pulse.
for p, pulse, event, modulus, initial in [
    (10, 11, 9, 7, 1),
    (13, 14, 12, 5, 1),
    (15, 16, 14, 6, 0),
]:
    for dest in (p, pulse):
        W[dest, p] = 1
        W[dest, pulse] = -modulus
        W[dest, event] = 1
    b[pulse] = -(modulus - 1)
    h0[p] = initial

V[0, 17] = 4
V[1, 16] = 3
V[2, 18] = 5
V[3, 14] = 5

np.savez("/work/answer.npz", W=W, b=b, V=V, c=c, h0=h0)
np.save("/work/initial_state.npy", h0[None, :])
print("Wrote /work/answer.npz and /work/initial_state.npy.")
print("Used units: 0–18; zero units: 19–28.")
print("Maximum tensor-entry magnitude:",
      max(float(np.max(np.abs(a))) for a in (W, b, V, c, h0)))
