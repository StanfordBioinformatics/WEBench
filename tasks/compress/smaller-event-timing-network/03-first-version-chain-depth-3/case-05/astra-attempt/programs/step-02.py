# WHY: Build an eight-unit network by weight-only coordinate changes and
# analytic fusion of two coprime clocks; no network is executed here.
import numpy as np
from sympy.ntheory.modular import crt

src = W
Sw, Sb, Sv, Sc, Sh = [np.asarray(src[k]) for k in ("W", "b", "V", "c", "h0")]

# Find all units structurally relevant to an output.
anc = set(np.flatnonzero(np.any(Sv != 0, axis=0)).tolist())
while True:
    expanded = anc | set(np.flatnonzero(np.any(Sw[sorted(anc)] != 0, axis=0)).tolist())
    if expanded == anc:
        break
    anc = expanded

# Positive coordinate changes commute exactly with ReLU.
idx = np.array([1, 2, 13, 5, 17, 7, 14, 9, 12, 19, 16])
scale = np.array([1, 2, 1/16, 4, 1/16, 2, 2, 32, 1/16, 2, 1/16], dtype=np.float64)
assert set(idx.tolist()) == anc
A = scale[:, None] * Sw[np.ix_(idx, idx)] / scale[None, :]
d = scale * Sb[idx]
O = Sv[:, idx] / scale[None, :]
z0 = scale * Sh[idx]

names = ["a", "p", "b", "q", "e", "x1", "p1", "x2", "p2", "x3", "p3"]
for i, name in enumerate(names):
    terms = [(names[j], float(A[i,j])) for j in np.flatnonzero(A[i])]
    print(name, "incoming:", terms, "bias:", d[i])
print("Normalized initial coordinates:", z0)
print("Output-relevant original indices:", sorted(anc))

# Verify the exact normal form from the supplied weights.
expected = np.zeros((11, 11), dtype=np.float64)
expected[0:2, 0] = 1
expected[0:2, 1] = -13
expected[2:4, 2] = 1
expected[2:4, 3] = -10
expected[4, [1, 3]] = 1
for lo, driver, reset in [(5, 4, 7), (7, 6, 8), (9, 8, 7)]:
    expected[lo:lo+2, driver] = 1
    expected[lo:lo+2, lo] = 1
    expected[lo:lo+2, lo+1] = -reset
assert np.array_equal(A, expected)
assert np.array_equal(d, [1, -10, 1, -7, -1, 0, -6, 0, -7, 0, -6])

# On their integer phase domains, the two clocks advance modulo 13 and 10.
# The delayed coincidence is the wrap indicator of their combined CRT phase.
n1, n2 = int(-A[0,1]), int(-A[2,3])
s0, period = map(int, crt([n1, n2], [int(z0[0]), int(z0[2])]))
r0 = (s0 - 1) % period

T = np.zeros((8, 8), dtype=np.float64)
tb = np.zeros(8, dtype=np.float64)
T[:2, 0] = 1
T[:2, 1] = -period
tb[:2] = [1, -(period - 3)]
T[2:, 1] = A[5:, 4]
T[2:, 2:] = A[5:, 5:]
tb[2:] = d[5:]

tv = np.zeros((4, 8), dtype=np.float64)
tv[:, 1] = O[:, 4]
tv[:, 2:] = O[:, 5:]
assert not np.any(O[:, :4])
th = np.concatenate(([float(r0), z0[4]], z0[5:])).astype(np.float64)

np.savez("/work/answer.npz", W=T, b=tb, V=tv, c=Sc.copy(), h0=th)
np.savez("/work/normalized_source.npz", W=A, b=d, V=O, c=Sc.copy(), h0=z0)
np.save("/work/source_initial.npy", Sh[None, :])
np.save("/work/target_initial.npy", np.pad(th, (0, 20-8))[None, :])

print("Combined period:", period, "initial phase:", r0)
print("Candidate W:\n", T)
print("Candidate b:", tb)
print("Candidate V:\n", tv)
print("Candidate h0:", th)
