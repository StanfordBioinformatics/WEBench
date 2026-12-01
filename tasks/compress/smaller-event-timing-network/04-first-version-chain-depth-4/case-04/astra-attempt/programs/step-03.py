# WHY: Verify the weight-only dependency reduction and write an analytic CRT-based compression.
# This block does not evaluate a network recurrence or produce behavioral targets.
import numpy as np
from sympy.ntheory.modular import crt

A, b, V, c, h0 = (np.asarray(W[k]) for k in ("W", "b", "V", "c", "h0"))

anc = set(np.flatnonzero(np.any(V != 0, axis=0)).tolist())
while True:
    expanded = anc | set(np.flatnonzero(np.any(A[sorted(anc)] != 0, axis=0)).tolist())
    if expanded == anc:
        break
    anc = expanded

idx = np.array([0, 5, 7, 21, 6, 19, 16, 14, 2, 9])
sc = np.array([16, 1/8, 1, 1/16, 4, 4, 1/8, 16, 1/4, 16])
names = ["a", "pa", "ea", "bclock", "pb", "eb", "q", "x", "p", "d"]
assert anc == set(idx.tolist())
An = sc[:, None] * A[np.ix_(idx, idx)] / sc[None, :]
bn = sc * b[idx]
Vn = V[:, idx] / sc[None, :]
hn = sc * h0[idx]
print("Output ancestors:", sorted(anc))
for i, name in enumerate(names):
    print(name, "incoming", [(names[j], An[i,j]) for j in range(10) if An[i,j]],
          "bias", bn[i], "supplied initial value", hn[i])
print("Normalized readout:\n", Vn)

# The two source clocks have phases modulo 12 and 13.
phase, period = map(int, crt([12, 13], [int(hn[0]), int(hn[3])]))
assert period == 156
# q is the one-step-delayed coincidence. The fused clock uses z in 1,...,period
# and q = relu(z-(period-1)); its phase is z == phase-1 (mod period).
z0 = (phase - 2) % period + 1

T = np.zeros((6, 6), dtype=np.float64)
tb = np.zeros(6, dtype=np.float64)
T[0, :2] = [1, -period]
tb[0] = 1
T[1, :2] = [1, -period]
tb[1] = 2-period
T[2, 1:4] = [1, 1, -8]
T[3, 1:4] = [1, 1, -8]
tb[3] = -7
T[4, 3] = 1

TV = np.zeros((4, 6), dtype=np.float64)
TV[0, 4] = 2
TV[1, 2] = 3/512
TV[2, 3] = 5
TV[3, 1] = 5
th = np.array([z0, hn[6], hn[7], hn[8], hn[9], 0], dtype=np.float64)
np.savez("/work/answer.npz", W=T, b=tb, V=TV, c=c.copy(), h0=th)

# Prepare two independently specified test initializations:
# the required initialization and one with the accumulator preloaded to 7.
# Both use the same analytically specified coordinate correspondence.
si = np.repeat(h0[None, :], 2, axis=0)
ti = np.zeros((2, 22), dtype=np.float64)
ti[:, :6] = th
si[1, 14] = 7/16
ti[1, 2] = 7
np.save("/work/source_inputs.npy", si)
np.save("/work/target_inputs.npy", ti)
print("CRT phase and period:", phase, period)
print("Target h0:", th)
print("Saved /work/answer.npz")
