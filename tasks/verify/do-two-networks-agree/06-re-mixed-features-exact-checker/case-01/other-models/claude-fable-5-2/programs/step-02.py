# WHY: Layer-1 analysis from weights only: interval bounds of each unit's pre-activation over the box, classify dead / always-active / unstable, and group unstable units by proportional (w,b) rows across A and B.
import numpy as np
from fractions import Fraction
Wt = np.load('/work/weights.npz')
def bounds1(Wm, b):
    s = np.abs(Wm).sum(1)
    return b - s, b + s
for N in 'AB':
    W1 = Wt[N+'_W1']; b1 = Wt[N+'_b1']
    lo, up = bounds1(W1, b1)
    dead = up <= 0
    act = lo >= 0
    unst = ~dead & ~act
    print(N, "dead", dead.sum(), "active", act.sum(), "unstable", unst.sum())
    print("  zero rows:", (np.abs(W1).sum(1)==0).sum())
    # margin info
    print("  dead up max:", up[dead].max() if dead.any() else None, " active lo min:", lo[act].min() if act.any() else None)
    print("  unstable: min up", up[unst].min(), "max lo", lo[unst].max())
    # sorted closeness
    print("  up values near 0 (dead):", np.sort(up[dead])[-5:])
    print("  lo values near 0 (act):", np.sort(lo[act])[:5])
    print("  unstable lo closest to 0:", np.sort(lo[unst])[-5:], " up closest:", np.sort(up[unst])[:5])
