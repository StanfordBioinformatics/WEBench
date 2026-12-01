# WHY: Construct weights directly from exact counter, divider, and AND recurrences;
# no network is run and no weights are fitted.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
W = np.zeros((24, 24), dtype=np.float64)
b = np.zeros(24, dtype=np.float64)
V = np.zeros((4, 24), dtype=np.float64)
c = np.array([-2, 0, -2, -2], dtype=np.float64)
h0 = np.zeros(24, dtype=np.float64)

# Each clock block stores (x, MAX, ZERO).
# Let r = x + 1 - modulus*MAX.
# Next block is (relu(r), relu(r-(modulus-2)), relu(1-r)).
def clock(indices, modulus, initial):
    x, mx, zero = indices
    W[x, x] = 1
    W[x, mx] = -modulus
    b[x] = 1

    W[mx, x] = 1
    W[mx, mx] = -modulus
    b[mx] = 3 - modulus

    W[zero, x] = -1
    W[zero, mx] = modulus

    h0[x] = initial
    h0[mx] = int(initial == modulus - 1)
    h0[zero] = int(initial == 0)

clock((0, 1, 2), 12, 0)
clock((3, 4, 5), 8, 4)
clock((6, 7, 8), 13, 0)

# A delayed Boolean AND: out(t+1) = relu(left(t)+right(t)-1).
def delayed_and(out, left, right):
    W[out, left] = 1
    W[out, right] = 1
    b[out] = -1

delayed_and(9, 2, 5)       # A
delayed_and(12, 11, 7)     # B
delayed_and(17, 1, 4)      # D
delayed_and(18, 11, 8)     # E

# Divider state: q in [0,m], pulse = 1 iff q=m.
# q-m*pulse is the accumulated event count modulo m.
# q' = q-m*pulse+event; pulse' = relu(q'-(m-1)).
def divider(q, pulse, event, modulus, initial):
    for row in (q, pulse):
        W[row, q] = 1
        W[row, pulse] = -modulus
        W[row, event] = 1
    b[pulse] = 1 - modulus
    h0[q] = initial

divider(10, 11, 9, 8, 4)    # G4
divider(13, 14, 12, 5, 3)   # G5
divider(15, 16, 14, 7, 3)   # G6

V[0, 17] = 4
V[1, 18] = 5
V[2, 14] = 1
V[3, 16] = 2

tensors = dict(W=W, b=b, V=V, c=c, h0=h0)
expected = dict(W=(24, 24), b=(24,), V=(4, 24), c=(4,), h0=(24,))
for name, array in tensors.items():
    assert array.shape == expected[name]
    assert array.dtype == np.float64
    assert np.all(np.isfinite(array))
    assert np.all(array == np.rint(array))
    assert np.max(np.abs(array)) <= 1e12

np.savez("/work/answer.npz", **tensors)
np.save("/work/start.npy", h0[None, :])
print("Wrote /work/answer.npz; 19 active units, 5 unused.")
print("Maximum tensor-entry magnitude:", max(np.max(np.abs(a)) for a in tensors.values()))
