# WHY: Extract the exact circuit: for each target unit, its incoming weights,
# input weights, bias; and per-unit distinct observed values across the probes
# to classify units (indicators vs analog vs counters).
import numpy as np
d = np.load('/work/_public.npz')
W,U,b,V,c = d['W'],d['U'],d['b'],d['V'],d['c']
z = np.load('/work/pass_1.npz')
S = z['source__state']
n = 42
from fractions import Fraction as F
for i in range(n):
    ins = [(j, F(W[i,j]).limit_denominator(4096)) for j in range(n) if W[i,j] != 0]
    s = " ".join(f"h{j}*{w}" for j,w in ins)
    print(f"ROW {i:2d}: {s} | U={F(U[i,0]).limit_denominator(4096)}x0+{F(U[i,1]).limit_denominator(4096)}x1+{F(U[i,2]).limit_denominator(4096)}x2 | b={F(b[i]).limit_denominator(4096)}")
print()
for j in range(n):
    s = " ".join(f"y{o}*{F(V[o,j]).limit_denominator(4096)}" for o in range(4) if V[o,j]!=0)
    print(f"V col {j:2d}: {s}")
print()
# distinct values per unit (rounded to 1e-9)
for j in range(n):
    vals = np.unique(np.round(S[:,:,j],9))
    print(f"unit {j:2d}: n_distinct={len(vals):5d} min={vals.min():+.6g} max={vals.max():+.6g} sample={vals[:8]}")
