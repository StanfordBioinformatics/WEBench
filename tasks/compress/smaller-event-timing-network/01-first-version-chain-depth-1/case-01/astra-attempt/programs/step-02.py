# WHY: Verify weight identities, derive clock congruences, and write the
# six-unit design analytically. This does not execute either network.
import numpy as np
from math import gcd, lcm
from sympy.ntheory.modular import crt

A = np.asarray(W["W"])
b = np.asarray(W["b"])
V = np.asarray(W["V"])
h = np.asarray(W["h0"])

# h[index] = scale * canonical_coordinate.
names = ["xA", "pA", "rA", "xB", "pB", "xC", "pC",
         "q", "xD", "pD", "s", "u"]
idx = np.array([7, 4, 14, 15, 11, 8, 16, 3, 5, 10, 13, 2])
scale = np.array([4, 32, 16, 16, 32, 4, 2, 4, .25, 8, .25, 4])
unused = sorted(set(range(17)) - set(idx))
assert np.all(A[np.ix_(idx, unused)] == 0)
assert np.all(V[:, unused] == 0)

An = A[np.ix_(idx, idx)] * scale[None, :] / scale[:, None]
bn = b[idx] / scale
hn = h[idx] / scale
Vn = V[:, idx] * scale[None, :]

expected = np.zeros((12, 12))
def row(i, terms):
    for name, coefficient in terms.items():
        expected[i, names.index(name)] = coefficient

row(0, {"xA": 1, "pA": -9})
row(1, {"xA": 1, "pA": -9})
row(2, {"xA": -1, "pA": 9})
row(3, {"xB": 1, "pB": -13})
row(4, {"xB": 1, "pB": -13})
row(5, {"xC": 1, "pC": -14})
row(6, {"xC": 1, "pC": -14})
row(7, {"pB": 1, "pC": 1})
row(8, {"xD": 1, "q": 1, "pD": -6})
row(9, {"xD": 1, "q": 1, "pD": -6})
row(10, {"q": 1, "rA": 1})
row(11, {"pA": 1, "pD": 1})
assert np.array_equal(An, expected)
assert np.array_equal(bn, [1, -6, 0, 1, -10, 1, -11, -1, 0, -5, -1, -1])
assert np.array_equal(hn, [1, 0, 0, 3, 0, 7, 0, 0, 2, 0, 0, 0])
expected_V = np.zeros((4, 12))
expected_V[0, 9] = 4
expected_V[1, 10] = 4
expected_V[2, 7] = 3
expected_V[3, 11] = 4
assert np.array_equal(Vn, expected_V)
assert np.array_equal(W["c"], [3, -1, 0, -2])

# Modular-counter invariants, solved as congruences rather than a rollout.
nA, nB, nC, nD = map(int, [-An[0,1], -An[3,4], -An[5,6], -An[8,9]])
phaseA = (nA - 1 - int(hn[0])) % nA
phaseB = (nB - 1 - int(hn[3])) % nB
phaseC = (nC - 1 - int(hn[5])) % nC
periodQ = lcm(nB, nC)
phaseQ = (int(crt([nB, nC], [phaseB, phaseC])[0]) + 1) % periodQ

initialD = int(hn[8])
phaseP = phaseQ + (nD - initialD - 1) * periodQ + 1
periodP = nD * periodQ

# rA is the one-step-delayed pA reset pulse.
phaseRA = (phaseA + 1) % nA
assert gcd(periodQ, nA) == 1
event_offset_S = ((phaseRA - phaseQ) * pow(periodQ, -1, nA)) % nA
initialS = nA - 1 - event_offset_S

# The u gate requires incompatible congruences: it is identically zero.
collision_gcd = gcd(nA, periodP)
assert (phaseP - phaseA) % collision_gcd != 0
print("Verified canonical parameter identities.")
print("q: period, phase =", periodQ, phaseQ)
print("pD: period, phase =", periodP, phaseP)
print("s: period, phase =", nA * periodQ,
      phaseQ + event_offset_S * periodQ + 1)
print("u collision obstruction: gcd =", collision_gcd,
      "; residue difference =", (phaseP - phaseA) % collision_gcd)

# Coordinates: [fast clock, q, six-event count, pD, nine-event count, s].
At = np.zeros((6, 6), dtype=np.float64)
At[0, [0, 1]] = [1, -periodQ]
At[1] = At[0]
At[2, [1, 2, 3]] = [1, 1, -nD]
At[3] = At[2]
At[4, [1, 4, 5]] = [1, 1, -nA]
At[5] = At[4]
bt = np.array([1, 3-periodQ, 0, 1-nD, 0, 1-nA], dtype=np.float64)
Vt = np.zeros((4, 6), dtype=np.float64)
Vt[0, 3] = 4
Vt[1, 5] = 4
Vt[2, 1] = 3
ct = np.array([3, -1, 0, -2], dtype=np.float64)
ht = np.array([periodQ-1-phaseQ, 0, initialD, 0, initialS, 0],
              dtype=np.float64)
np.savez("/work/answer.npz", W=At, b=bt, V=Vt, c=ct, h0=ht)
np.save("/work/source_start.npy", h.reshape(1, 17))
candidate_start = np.zeros((1, 17), dtype=np.float64)
candidate_start[0, :6] = ht
np.save("/work/candidate_start.npy", candidate_start)
print("Saved /work/answer.npz; initial parameters:", ht)
