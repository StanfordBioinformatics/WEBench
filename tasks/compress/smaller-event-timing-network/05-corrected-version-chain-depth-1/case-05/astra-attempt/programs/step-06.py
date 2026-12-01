# WHY: Compare EXECUTE results only; construct additional diagnostic inputs
# using the previously stated invariant/CRT mapping, without running a network.
import numpy as np
from sympy.ntheory.modular import crt

s = np.load("/work/pass_1.npz")["source__outputs"]
t = np.load("/work/pass_2.npz")["answer__outputs"]
print("Original initial states: maximum error =", np.max(np.abs(s-t)))
print("Bitwise-equal arrays:", np.array_equal(s, t))
for j in range(4):
    indices = np.flatnonzero(s[0, :, j] != W["c"][j])
    print("Output", j, "recorded event indices:", indices.tolist())

# Independently chosen source input: aligned clock phase coordinates.
source_input = np.array(W["h0"], dtype=np.float64, copy=True)
source_input[4] = 32 * 8
source_input[10] = 32 * 9
source_input[5] = 10 / 16

PA, PB, PC = 11, 12, 13
qa, qb, qc = PA-1-8, PB-1-9, PC-1-10
e, pe = map(int, crt([PB, PC], [qb, qc]))
e = (e+1) % pe
f, pf = map(int, crt([PA, pe], [(qa+1) % PA, e]))
f = (f+1) % pf
p = e + (5-3-1)*pe + 1

periods = [pf, pf, 5*pe, pe]
phases = [(f+1) % pf, f, p, e]
target_input = np.zeros(14, dtype=np.float64)
for j, (period, phase) in enumerate(zip(periods, phases)):
    target_input[2*j] = (period-1-phase) % period
    target_input[2*j+1] = float(target_input[2*j] == period-1)

np.save("/work/source_aligned.npy", source_input[None, :])
np.save("/work/target_aligned.npy", target_input[None, :])
print("Prepared aligned-clock diagnostic inputs; submitted tensors unchanged.")
