# WHY: Write weights directly from exact integer counter and event-divider recurrences.
import numpy as np

W = np.zeros((29, 29), dtype=np.float64)
b = np.zeros(29, dtype=np.float64)
V = np.zeros((4, 29), dtype=np.float64)
c = np.array([0, 3, 1, -2], dtype=np.float64)
h0 = np.zeros(29, dtype=np.float64)

# Clock blocks: value, MAX, ZERO.
for base, m, initial in [(0, 7, 5), (3, 11, 1), (6, 12, 3)]:
    x, mx, zero = base, base + 1, base + 2
    W[x, x], W[x, mx], b[x] = 1, -m, 1
    W[mx, x], W[mx, mx], b[mx] = 1, -m, 3-m
    W[zero, mx] = 1
    h0[x] = initial

def delayed_and(dst, left, right):
    W[dst, left] = W[dst, right] = 1
    b[dst] = -1

# Divider: u is the residue with a wrap temporarily represented by m.
# p=relu(u-m+2), q=relu(u-m+1); p-2q indicates u=m-1.
# u'=u+event-m*g; g'=relu(p-2q+event-1).
def divider(base, m, initial, event):
    u, p, q, g = range(base, base + 4)
    for dst in (u, p, q):
        W[dst, u] = W[dst, event] = 1
        W[dst, g] = -m
    b[p], b[q] = 2-m, 1-m
    W[g, p], W[g, q], W[g, event], b[g] = 1, -2, 1, -1
    h0[u] = initial

delayed_and(9, 1, 4)       # A
divider(10, 7, 4, 9)       # G4 pulse: unit 13
delayed_and(14, 13, 8)     # B
divider(15, 5, 2, 14)      # G5 pulse: unit 18
divider(19, 5, 2, 18)      # G6 pulse: unit 22
delayed_and(23, 2, 5)      # D
delayed_and(24, 13, 7)     # E

V[0, 23], V[1, 24], V[2, 18], V[3, 22] = 2, 4, 1, 4

np.savez("/work/answer.npz", W=W, b=b, V=V, c=c, h0=h0)
np.save("/work/initial.npy", h0[None, :])
print("Wrote /work/answer.npz and its starting-state input file.")
