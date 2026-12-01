# WHY: Construct weights directly from exact counter and event-divider recurrences; no network is run here.
import numpy as np
import json

H = 29
W = np.zeros((H, H), dtype=np.float64)
b = np.zeros(H, dtype=np.float64)
V = np.zeros((4, H), dtype=np.float64)
c = np.array([0, 3, 1, -2], dtype=np.float64)
h0 = np.zeros(H, dtype=np.float64)

# Clock block: x, MAX, ZERO.
# x' = relu(x + 1 - m*MAX)
# MAX' = relu(x + 3 - m - m*MAX)
# ZERO' = MAX
for base, modulus, initial in [(0, 7, 5), (3, 11, 1), (6, 12, 3)]:
    x, mx, zero = base, base + 1, base + 2
    W[x, x] = 1
    W[x, mx] = -modulus
    b[x] = 1
    W[mx, x] = 1
    W[mx, mx] = -modulus
    b[mx] = 3 - modulus
    W[zero, mx] = 1
    h0[x] = initial
    # All three specified initial values are neither MAX nor ZERO.

def delayed_and(dst, left, right):
    W[dst, left] = 1
    W[dst, right] = 1
    b[dst] = -1

# Event-divider block: u, p, q, g.
# u stores the residue, except that a just-completed wrap is stored as m.
# p = relu(u - (m-2)); q = relu(u - (m-1)).
# p - 2*q indicates u=m-1.
# u' = u + event - m*g
# g' = relu(p - 2*q + event - 1).
def divider(base, modulus, initial, event):
    u, p, q, g = range(base, base + 4)
    for dst in (u, p, q):
        W[dst, u] = 1
        W[dst, event] = 1
        W[dst, g] = -modulus
    b[p] = 2 - modulus
    b[q] = 1 - modulus
    W[g, p] = 1
    W[g, q] = -2
    W[g, event] = 1
    b[g] = -1
    h0[u] = initial
    # Here initial <= m-2, so p=q=g=0 initially.

delayed_and(9, 1, 4)       # A
divider(10, 7, 4, 9)       # G4: pulse at unit 13
delayed_and(14, 13, 8)     # B
divider(15, 5, 2, 14)      # G5: pulse at unit 18
divider(19, 5, 2, 18)      # G6: pulse at unit 22
delayed_and(23, 2, 5)      # D
delayed_and(24, 13, 7)     # E

V[0, 23] = 2
V[1, 24] = 4
V[2, 18] = 1
V[3, 22] = 4

np.savez("/work/answer.npz", W=W, b=b, V=V, c=c, h0=h0)
np.save("/work/initial.npy", h0[None, :])

manifest = {
    "0-2": "C1: value, MAX, ZERO",
    "3-5": "C2: value, MAX, ZERO",
    "6-8": "C3: value, MAX, ZERO",
    "9": "A",
    "10-13": "G4 divider: u, p, q, pulse",
    "14": "B",
    "15-18": "G5 divider: u, p, q, pulse",
    "19-22": "G6 divider: u, p, q, pulse",
    "23": "D",
    "24": "E",
    "25-28": "unused zero units"
}
with open("/work/design.json", "w") as f:
    json.dump(manifest, f, indent=2)

assert set(np.load("/work/answer.npz").files) == {"W", "b", "V", "c", "h0"}
assert all(np.isfinite(a).all() and np.max(np.abs(a)) <= 1e12
           for a in (W, b, V, c, h0))
print("Wrote /work/answer.npz: 29 units, 25 active, integer-valued float64 tensors.")
