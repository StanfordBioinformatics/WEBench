# WHY: Derive event periods algebraically and write four exact two-unit counters;
# this does not execute a network or fit weights to examples.
import numpy as np
from sympy.ntheory.modular import crt

# Simultaneous counter conditions, before the one-step event delay.
a_source, pa = map(int, crt([8, 11], [(-6) % 8, (10 - 3) % 11]))
d_source, pd = map(int, crt([8, 11], [(7 - 6) % 8, (-3) % 11]))
a_first = a_source + 1
d_first = d_source + 1

# With initial count 1, G4 accepts A event numbers 6, 13, ...
g4_first = a_first + 5 * pa + 1
p4 = 7 * pa

# Intersect G4's arithmetic progression with the C3 conditions.
b_index = ((5 - g4_first) * pow(p4, -1, 9)) % 9
e_index = ((6 - g4_first) * pow(p4, -1, 9)) % 9
b_first = g4_first + b_index * p4 + 1
e_first = g4_first + e_index * p4 + 1
pb = pe = 9 * p4

# G5 accepts B event numbers 4, 9, ...; G6 accepts G5 numbers 6, 12, ...
g5_first = b_first + 3 * pb + 1
p5 = 5 * pb
g6_first = g5_first + 5 * p5 + 1
p6 = 6 * p5

signals = [
    ("D", d_first, pd, 4),
    ("G6", g6_first, p6, 3),
    ("E", e_first, pe, 5),
    ("G5", g5_first, p5, 5),
]

W = np.zeros((8, 8), dtype=np.float64)
b = np.zeros(8, dtype=np.float64)
V = np.zeros((4, 8), dtype=np.float64)
c = np.array([1, 3, 3, 1], dtype=np.float64)
h0 = np.zeros(8, dtype=np.float64)

for j, (name, first, period, amplitude) in enumerate(signals):
    assert 0 < first < period
    u, v = 2*j, 2*j + 1
    W[u, u] = W[v, u] = 1
    W[u, v] = W[v, v] = -period
    b[u] = 1
    b[v] = 2 - period
    h0[u] = period - first
    V[j, v] = amplitude

tensors = dict(W=W, b=b, V=V, c=c, h0=h0)
assert all(a.dtype == np.float64 and np.isfinite(a).all()
           and np.max(np.abs(a)) <= 1e12 for a in tensors.values())
np.savez("/work/answer.npz", **tensors)

print("Analytically derived pulse schedules:")
for name, first, period, amplitude in signals:
    print(f"{name}: first={first}, period={period}, amplitude={amplitude}")
print("h0 =", h0.tolist())
print("Saved /work/answer.npz; no network execution performed.")
