# WHY: Construct the weights directly from exact clock, Boolean-gate,
# and event-divider recurrences; inspect tensors without running a network.
import numpy as np
from pathlib import Path

Path("/work").mkdir(parents=True, exist_ok=True)
H = 29
W = np.zeros((H, H), dtype=np.float64)
b = np.zeros(H, dtype=np.float64)
V = np.zeros((4, H), dtype=np.float64)
c = np.array([1, 0, 2, 2], dtype=np.float64)
h0 = np.zeros(H, dtype=np.float64)

# Clock blocks: (counter q, MAX p, ZERO z).
# q' = q + 1 - m*p
# p' = relu(q + 1 - m*p - (m-2))
# z' = p
for q, p, z, m, initial in [
    (0, 1, 2, 11, 5),
    (3, 4, 5, 6, 2),
    (6, 7, 8, 10, 7),
]:
    W[q, q] = 1
    W[q, p] = -m
    b[q] = 1
    W[p, q] = 1
    W[p, p] = -m
    b[p] = 3 - m
    W[z, p] = 1
    h0[q] = initial
    h0[p] = int(initial == m - 1)
    h0[z] = int(initial == 0)

# One-step delayed conjunctions on binary inputs.
def conjunction(out, left, right):
    W[out, left] = 1
    W[out, right] = 1
    b[out] = -1

conjunction(9, 1, 4)     # A' = MAX_C1 AND MAX_C2
conjunction(12, 11, 8)   # B' = G4 AND ZERO_C3
conjunction(17, 2, 5)    # D' = ZERO_C1 AND ZERO_C2
conjunction(18, 11, 7)   # E' = G4 AND MAX_C3

# Event-divider blocks: r = (n mod m) + m*g.
for r, g, event, m, initial in [
    (10, 11, 9, 7, 5),    # G4 counts A
    (13, 14, 12, 8, 6),   # G5 counts B
    (15, 16, 14, 7, 4),   # G6 counts G5
]:
    for row in (r, g):
        W[row, r] = 1
        W[row, event] = 1
        W[row, g] = -m
    b[g] = -(m - 1)
    h0[r] = initial

V[0, 18] = 2  # 1 + 2*E
V[1, 16] = 1  # G6
V[2, 14] = 5  # 2 + 5*G5
V[3, 17] = 4  # 2 + 4*D

tensors = dict(W=W, b=b, V=V, c=c, h0=h0)
expected = {
    "W": (29, 29), "b": (29,), "V": (4, 29),
    "c": (4,), "h0": (29,)
}
for name, array in tensors.items():
    assert array.shape == expected[name]
    assert array.dtype == np.float64
    assert np.isfinite(array).all()
    assert np.equal(array, np.rint(array)).all()
    assert np.max(np.abs(array)) <= 1e12

np.savez("/work/answer.npz", **tensors)
print("Saved /work/answer.npz")
print("Used units: 0–18; zero units: 19–28.")
print("Largest absolute tensor entry:",
      max(float(np.max(np.abs(a))) for a in tensors.values()))
print("Only construction and static tensor checks performed; no network execution.")
