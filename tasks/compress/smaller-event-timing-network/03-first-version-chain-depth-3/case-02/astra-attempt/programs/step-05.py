# WHY: Construct diagnostic initial parameters by the same algebraic clock transformation, without evaluating either network.
import numpy as np
from sympy.ntheory.modular import crt

d = np.load("/work/algebraic_design.npz")
A, z0 = d["A"], d["z0"]
indices, scales = d["indices"], d["scales"]
source_initial = np.array(W["h0"], copy=True)

# Choose new initial residues at the top of each ordinary counter range.
residues = {}
for p, q in [(9, 10), (11, 12), (14, 15)]:
    M = int(-A[p, q])
    residues[p] = M-1
    source_initial[int(indices[p])] = (M-1)/scales[p]

La, Lb, Ld = [int(-A[i, i+1]) for i in (0, 2, 4)]
pa, pb, pd = [int(L-1-z0[i]) for L, i in zip((La, Lb, Ld), (0, 2, 4))]
pe, Pe = map(int, crt([Lb, Ld], [(pb+1) % Lb, (pd+2) % Ld]))

def divided(p, P, M, r):
    return p+(M-r-1)*P+1, M*P

pu, Pu = divided(pe, Pe, int(-A[9,10]), residues[9])
pv, Pv = divided(pu, Pu, int(-A[11,12]), residues[11])
pg, Pg = map(int, crt([La, Pv], [(pa+2) % La, (pv+1) % Pv]))
pw, Pw = divided(pg, Pg, int(-A[14,15]), residues[14])

periods = np.array([Pu, Pe, Pw, Pg], dtype=np.int64)
phases = np.array([pu, pe, pw, pg], dtype=np.int64)
assert np.array_equal(periods, d["periods"])
assert np.all((phases > 0) & (phases < periods))

target_initial = np.zeros(21, dtype=np.float64)
target_initial[:8:2] = periods-1-phases
np.save("/work/diagnostic_inputs.npy", np.stack([source_initial, target_initial]))
print("Diagnostic pulse-phase parameters:", phases)
print("Submitted answer file has not been changed.")
