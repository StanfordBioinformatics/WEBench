# WHY: Verify the normalized mechanism directly from weights, then write an
# exact clock-fusion transformation. This does not execute either network.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
A, b, V, c, h = (np.asarray(W[k]) for k in ("W", "b", "V", "c", "h0"))

live = set(np.flatnonzero(np.any(V != 0, axis=0)).tolist())
while True:
    expanded = live | set(np.flatnonzero(np.any(A[sorted(live)] != 0, axis=0)).tolist())
    if expanded == live:
        break
    live = expanded
print("Output-relevant source units:", sorted(live))

# Canonical coordinates: a,e,d,x,f,z,Q,G,Dz,Dg.
ids = np.array([6, 7, 10, 12, 0, 4, 13, 1, 16, 14])
s = np.array([32, 1/8, 8, 1/2, 32, 16, 1/16, 1/4, 1/2, 1/16],
             dtype=np.float64)
assert set(ids.tolist()) == live
An = A[np.ix_(ids, ids)] * s[None, :] / s[:, None]
bn = b[ids] / s
Vn = V[:, ids] * s[None, :]
hn = h[ids] / s

expected = np.zeros((10, 10))
expected[0, [0, 1]] = [1, -11]
expected[1, [0, 1]] = [1, -11]
expected[2, [0, 1]] = [-1, 11]
expected[3, [3, 4]] = [1, -12]
expected[4, [3, 4]] = [1, -12]
expected[5, [2, 4]] = [1, 1]
expected[6, [5, 6, 7]] = [1, 1, -8]
expected[7, [5, 6, 7]] = [1, 1, -8]
expected[8, 5] = 1
expected[9, 7] = 1
expected_b = np.array([1, -8, 0, 1, -9, -1, 0, -7, 0, 0])
expected_V = np.zeros((4, 10))
expected_V[0, 8] = 1
expected_V[1, 9] = 1
expected_V[2, 5] = 5
expected_V[3, 7] = 3
assert np.array_equal(An, expected)
assert np.array_equal(bn, expected_b)
assert np.array_equal(Vn, expected_V)
print("Normalized coefficient identities: exact")
print("Normalized supplied initial state:", hn)

# Invariant family:
# a in {0,...,10}, e=1[a=10], d=1[a=0];
# x in {0,...,11}, f=1[x=11].
# Both phases advance by one modulo their respective lengths.
# z=1[a=1 and x=0], since it delays the coincidence d=f=1.
# P=(12*a - 11*x - 13) mod 132 advances by one modulo 132,
# and z=1[P=131]. This is a state-coordinate transformation, not a rollout.
a0, e0, d0, x0, f0, z0, Q0, G0, Dz0, Dg0 = hn
assert a0 == int(a0) and 0 <= a0 <= 10
assert x0 == int(x0) and 0 <= x0 <= 11
assert e0 == int(a0 == 10) and d0 == int(a0 == 0)
assert f0 == int(x0 == 11)
assert z0 == int(a0 == 1 and x0 == 0)
P0 = float((12 * int(a0) - 11 * int(x0) - 13) % 132)
assert z0 == int(P0 == 131)

# Target coordinates: P,z,Q,G,Dz,Dg,unused,unused.
At = np.zeros((8, 8), dtype=np.float64)
bt = np.zeros(8, dtype=np.float64)
Vt = np.zeros((4, 8), dtype=np.float64)
At[0, [0, 1]] = [1, -132]
bt[0] = 1
At[1, [0, 1]] = [1, -132]
bt[1] = -130
At[2, [1, 2, 3]] = [1, 1, -8]
At[3, [1, 2, 3]] = [1, 1, -8]
bt[3] = -7
At[4, 1] = 1
At[5, 3] = 1
Vt[0, 4] = 1
Vt[1, 5] = 1
Vt[2, 1] = 5
Vt[3, 3] = 3
ht = np.array([P0, z0, Q0, G0, Dz0, Dg0, 0, 0], dtype=np.float64)

np.savez("/work/answer.npz", W=At, b=bt, V=Vt, c=c.copy(), h0=ht)
np.save("/work/source_start.npy", h[None, :])
candidate_input = np.zeros((1, 17), dtype=np.float64)
candidate_input[0, :8] = ht
np.save("/work/candidate_start.npy", candidate_input)
print("Target initial state:", ht)
print("Saved /work/answer.npz")
