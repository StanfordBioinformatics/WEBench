# WHY: Correct the analytic delay indexing and regenerate the fixed design;
# no execution results or simulated activations are used.
import numpy as np
from sympy.ntheory.modular import crt

d = dict(np.load("/work/timing_design.npz"))
A, h = d["normalized_W"], d["normalized_h0"]
Pa, Pb = int(-A[0,1]), int(-A[3,4])
Ka, Kb = int(-A[6,7]), int(-A[8,9])
a0, z0, u0, v0 = map(int, h[[0,3,6,8]])
r = int(W["rate"][0])

# At output time t, the coincidence reads da(t-1) and pb(t-1):
# t-1+a0 == 0 (mod Pa)
# t-1+z0 == Pb-1 (mod Pb).
E, L = map(int, crt([Pa, Pb], [(1-a0) % Pa, (-z0) % Pb]))
U, Lu = E + (Ka-u0-1)*L + 1, Ka*L
D, Ld = U + (Kb-v0-1)*Lu + 1, Kb*Lu
source_periods = np.array([L, Ld, Ld, Ld], dtype=np.int64)
source_offsets = np.array([E, D, D+2, D+1], dtype=np.int64)
phases = np.array([
    (int(s)*pow(r, -1, int(p))) % int(p)
    for s, p in zip(source_offsets, source_periods)
], dtype=np.int64)

Wt = np.zeros((8,8), dtype=np.float64)
bt = np.zeros(8, dtype=np.float64)
Vt = np.zeros((4,8), dtype=np.float64)
ht = np.zeros(8, dtype=np.float64)
gains = d["normalized_V"][[0,1,2,3], [5,9,11,10]]
for j, (p, phase, gain) in enumerate(zip(source_periods, phases, gains)):
    i = 2*j
    Wt[i:i+2,i:i+2] = [[1,-p],[1,-p]]
    bt[i:i+2] = [1,3-p]
    ht[i:i+2] = [(p-1-phase) % p, int(phase == 0)]
    Vt[j,i+1] = gain
    assert (r*phase-source_offsets[j]) % p == 0
    assert 0 <= source_offsets[j] < p
    assert 0 <= ht[i] < p
    assert ht[i+1] == int(ht[i] == p-1)

np.savez("/work/answer.npz", W=Wt, b=bt, V=Vt,
         c=np.array(W["c"], dtype=np.float64), h0=ht)
d.update(source_periods=source_periods, source_offsets=source_offsets,
         target_periods=source_periods, target_phases=phases)
np.savez("/work/timing_design.npz", **d)
target_input = np.zeros((1,20), dtype=np.float64)
target_input[0,:8] = ht
np.save("/work/target_initial.npy", target_input)

print("source (period, offset):", list(zip(source_periods.tolist(), source_offsets.tolist())))
print("target (period, phase):", list(zip(source_periods.tolist(), phases.tolist())))
print("target h0:", ht)
print("max parameter magnitude:", max(np.max(np.abs(x)) for x in [Wt,bt,Vt,ht,W["c"]]))
