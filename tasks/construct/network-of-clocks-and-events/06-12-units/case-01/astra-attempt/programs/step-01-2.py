# WHY: Derive pulse phases algebraically and write exact two-unit clocks.
# This does not execute a network or fit weights to behavioral examples.
import numpy as np
from sympy.ntheory.modular import solve_congruence

zero_phase, base_period = map(int, solve_congruence((0, 12), (4, 8)))
max_phase, d_period = map(int, solve_congruence((11, 12), (3, 8)))

a_first = zero_phase + 1
g4_first = a_first + 1 + (8 - 4 - 1) * base_period
g4_period = 8 * base_period
inv = pow(g4_period, -1, 13)

b_index = ((12 - g4_first) * inv) % 13
e_index = (-g4_first * inv) % 13
b_first = g4_first + g4_period * b_index + 1
b_period = 13 * g4_period
e_first = g4_first + g4_period * e_index + 1

g5_first = b_first + 1 + (5 - 3 - 1) * b_period
g5_period = 5 * b_period
g6_first = g5_first + 1 + (7 - 3 - 1) * g5_period
g6_period = 7 * g5_period

clocks = [
    ("D", d_period, max_phase + 1, 4),
    ("E", b_period, e_first, 5),
    ("G5", g5_period, g5_first, 1),
    ("G6", g6_period, g6_first, 2),
]

W = np.zeros((12, 12), dtype=np.float64)
b = np.zeros(12, dtype=np.float64)
V = np.zeros((4, 12), dtype=np.float64)
c = np.array([-2, 0, -2, -2], dtype=np.float64)
h0 = np.zeros(12, dtype=np.float64)

for j, (name, period, first, amplitude) in enumerate(clocks):
    assert 0 < first < period
    u, v = 2*j, 2*j+1
    # q = u - period*v; q advances modulo period.
    # v is the pulse indicating wraparound.
    W[u, u] = W[v, u] = 1
    W[u, v] = W[v, v] = -period
    b[u] = 1
    b[v] = 2 - period
    h0[u] = period - first
    V[j, v] = amplitude

tensors = dict(W=W, b=b, V=V, c=c, h0=h0)
shapes = dict(W=(12,12), b=(12,), V=(4,12), c=(4,), h0=(12,))
for name, a in tensors.items():
    assert a.shape == shapes[name]
    assert a.dtype == np.float64
    assert np.isfinite(a).all()
    assert np.max(np.abs(a)) <= 1e12
    assert np.equal(a, np.floor(a)).all()

np.savez("/work/answer.npz", **tensors)
print("Clocks (signal, period, first pulse, amplitude):", clocks)
print("Initial state:", h0.tolist())
print("Largest entry magnitude:", max(np.max(np.abs(a)) for a in tensors.values()))
print("Saved /work/answer.npz; schema, finiteness, integrality and bounds checked.")
