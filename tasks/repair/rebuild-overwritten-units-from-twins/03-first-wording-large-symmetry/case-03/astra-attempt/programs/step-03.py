# WHY: Check exact hyperplane orbits, derive missing affine rows, and test orientation ambiguity using only weight identities.
import numpy as np
from fractions import Fraction
from collections import defaultdict
D=np.load("/work/given.npz")
S=np.load("/work/structure.npz")
E=S["E"]; group=S["group"]; signs=S["signs"]
def orbit(a):
    return {tuple(a[p])+(float(a[-1]),) for p in group}
# Dividing by bias identifies affine hyperplanes up to either sign and scale, exactly.
projective=defaultdict(list)
for u,a in enumerate(E):
    q=tuple(Fraction(float(v))/Fraction(float(a[-1])) for v in a)
    keys={tuple(q[i] for i in p)+(q[-1],) for p in group}
    projective[min(keys)].append(u)
print("Exact projective orbit classes:")
for key,us in projective.items():
    keys={tuple(key[i] for i in p)+(key[-1],) for p in group}
    print("members",us,"orbit size",len(keys),
          "signed kink amplitudes",[float(signs[u]*abs(E[u,-1])) for u in us])
# The intact, incomplete orbits have representatives 0 and 6.
missing=[]
for rep in (0,6):
    full=orbit(E[rep])
    present={tuple(a) for a in E if tuple(a) in full}
    gaps=sorted(full-present)
    print("\nRepresentative",rep,"present",len(present),"missing",len(gaps))
    for a in gaps: print(np.array(a))
    missing.extend(gaps)
M=np.array(missing,dtype=np.float64)
assert M.shape==(4,14)
invariant_flips=[]
for mask in range(16):
    correction=sum((M[j] for j in range(4) if mask & (1<<j)),start=np.zeros(14))
    if all(np.array_equal(correction[:13],correction[p]) for p in group):
        invariant_flips.append(mask)
print("\nOrientation-flip masks with invariant affine correction:",invariant_flips)
np.save("/work/missing_effective_rows.npy",M)
