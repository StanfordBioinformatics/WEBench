# WHY: Resolve contradictions in my hand-reading: print raw rows with full
# precision and verify suspicious recurrences (rows 7, 21, 26) at steps where
# the units are hot, plus exact value sets per unit.
import numpy as np
from fractions import Fraction as F
np.set_printoptions(precision=17, linewidth=250)
d = np.load('/work/_public.npz')
W,U,b,V,c = d['W'],d['U'],d['b'],d['V'],d['c']
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
for i in (7,21,26,12,27,24,28,25,39,36,0):
    row = W[i]; nz = [(j, F(row[j]).limit_denominator(10**6)) for j in range(42) if row[j]!=0]
    print(f"row {i:2d}: W entries {[(j,str(w)) for j,w in nz]} U={[str(F(v).limit_denominator(10**6)) for v in U[i]]} b={F(b[i]).limit_denominator(10**6)}")
print()
# verify row 21 and row 7 at hot steps
for unit in (21,7,27,24,28):
    idx = np.argwhere(S[:,:,unit] > 0)
    print(f"unit {unit}: #hot={len(idx)}, first hot (seq,t):", idx[:5].tolist())
    for (si,t) in idx[:3]:
        pre = S[si,t-1,:] if t>0 else np.zeros(42)
        arg = W[unit] @ pre + U[unit] @ X[si,t,:] + b[unit]
        print(f"   seq{si} t={t}: value={S[si,t,unit]!r} pre-act={arg!r}")
        # contributions
        contrib = {j: W[unit,j]*pre[j] for j in range(42) if W[unit,j]!=0}
        print(f"     contributions: {[(j, round(v,6)) for j,v in contrib.items()]}, Ux={U[unit] @ X[si,t,:]}, b={b[unit]}")
