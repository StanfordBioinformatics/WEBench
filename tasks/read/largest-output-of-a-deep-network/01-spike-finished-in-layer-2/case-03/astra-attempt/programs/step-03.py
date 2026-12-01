# WHY: Identify exact proportional preactivation rows, a weight-only algebraic simplification.
import numpy as np
from fractions import Fraction

def groups(A):
    out = {}
    for i, row in enumerate(A):
        nz = np.flatnonzero(row)
        if not len(nz):
            key, scale = tuple(row), 1.
        else:
            scale = row[nz[0]]
            key = tuple(Fraction(float(v))/Fraction(float(scale)) for v in row)
        out.setdefault(key, []).append((i, scale))
    return out

for k in range(1,7):
    A = np.column_stack((W[f"W{k}"], W[f"b{k}"]))
    G = groups(A)
    print(f"\nLayer {k}: {len(G)} distinct rows up to signed scaling")
    for vals in G.values():
        i, s = vals[0]
        print(" representative", i, "members/relative scales", [(j, float(t/s)) for j,t in vals])
