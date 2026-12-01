# WHY: Derive clock parameters from the weights, solve timing congruences,
# and write the prescribed two-unit-per-output design. No network is run.
import numpy as np
from sympy.ntheory.modular import crt
from pathlib import Path

S = W
A = np.asarray(S["W"])
b = np.asarray(S["b"])
h = np.asarray(S["h0"])
r = int(S["rate"][0])

# Coordinate scalings derived from source weights.
# a=h[0]/32, pa=8*h[11], da=8*h[1]
# z=h[15], pb=h[14], e=h[7]/8
# u=4*h[17], pu=4*h[6]
# v=h[16]/8, pv=32*h[13]
# d1=h[18]/16, d2=8*h[2]
names = ["a", "pa", "da", "z", "pb", "e", "u", "pu", "v", "pv", "d1", "d2"]
indices = np.array([0, 11, 1, 15, 14, 7, 17, 6, 16, 13, 18, 2])
scale = np.array([1/32, 8, 8, 1, 1, 1/8, 4, 4, 1/8, 32, 1/16, 8])
outside = sorted(set(range(20)) - set(indices.tolist()))
assert not np.any(A[np.ix_(indices, outside)])
An = scale[:, None] * A[np.ix_(indices, indices)] / scale[None, :]
bn = scale * b[indices]
hn = scale * h[indices]
Vn = np.asarray(S["V"])[:, indices] / scale[None, :]
assert not np.any(np.asarray(S["V"])[:, outside])

for k, name in enumerate(names):
    terms = [(names[j], float(An[k,j])) for j in np.flatnonzero(An[k])]
    print(f"{name}: incoming={terms}, bias={bn[k]}, initial_coordinate={hn[k]}")
print("normalized readout:\n", Vn)

Pa = int(-An[0,1])
Pb = int(-An[3,4])
Ka = int(-An[6,7])
Kb = int(-An[8,9])
a0, z0, u0, v0 = map(int, hn[[0,3,6,8]])

# e is one step after coincidence of the reset flag of clock a
# and the terminal pulse of clock z.
residues = [(1-a0) % Pa, (-1-z0) % Pb]
E, L = map(int, crt([Pa, Pb], residues))
assert L == Pa * Pb

# An event increments each counter by one; its pulse occurs one step later.
U = E + (Ka-u0-1)*L + 1
Lu = Ka*L
D = U + (Kb-v0-1)*Lu + 1
Ld = Kb*Lu

# Source output ordering: e, pv, d2, d1.
source_periods = [L, Ld, Ld, Ld]
source_offsets = [E, D, D+2, D+1]
periods, phases = [], []
for p, s in zip(source_periods, source_offsets):
    assert 0 <= s < p
    assert np.gcd(r, p) == 1
    periods.append(p)
    phases.append((s * pow(r, -1, p)) % p)

# Clock invariant: x in {0,...,P-1}, q=1 iff x=P-1.
# x' = relu(x - P*q + 1)
# q' = relu(x - P*q + 3-P)
# Output q is a unit pulse of period P.
Wt = np.zeros((8,8), dtype=np.float64)
bt = np.zeros(8, dtype=np.float64)
Vt = np.zeros((4,8), dtype=np.float64)
ht = np.zeros(8, dtype=np.float64)
gains = [Vn[0,5], Vn[1,9], Vn[2,11], Vn[3,10]]
for j, (p, phase, gain) in enumerate(zip(periods, phases, gains)):
    i = 2*j
    Wt[i:i+2, i:i+2] = [[1, -p], [1, -p]]
    bt[i:i+2] = [1, 3-p]
    ht[i:i+2] = [(p-1-phase) % p, int(phase == 0)]
    Vt[j,i+1] = gain

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", W=Wt, b=bt, V=Vt,
         c=np.array(S["c"], dtype=np.float64), h0=ht)
np.savez("/work/timing_design.npz",
         normalized_W=An, normalized_b=bn, normalized_h0=hn,
         normalized_V=Vn,
         source_periods=np.array(source_periods),
         source_offsets=np.array(source_offsets),
         target_periods=np.array(periods), target_phases=np.array(phases))

# EXECUTE inputs: source from supplied h0 and target from its designed h0.
np.save("/work/source_initial.npy", np.array(S["h0"], dtype=np.float64)[None,:])
target_input = np.zeros((1,20), dtype=np.float64)
target_input[0,:8] = ht
np.save("/work/target_initial.npy", target_input)

print("source timing (period, offset):", list(zip(source_periods, source_offsets)))
print("target timing (period, phase):", list(zip(periods, phases)))
print("target h0:", ht)
print("readout gains:", gains)
print("Saved /work/answer.npz")
