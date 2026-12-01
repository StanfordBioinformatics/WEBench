# WHY: Algebraically merge proportional second-layer units and inspect the normalized output weights.
import numpy as np
from fractions import Fraction
from math import lcm,gcd
from functools import reduce
s=np.load("/work/source_weights.npz")
p=np.load("/work/collapse1.npz")
np.set_printoptions(precision=14,suppress=True,linewidth=180)
rows=[]; groups=[]; scales=[]
for i,v in enumerate(p["B2"]):
    pivot=np.flatnonzero(np.abs(v)>1e-12)[0]
    qs=[Fraction(float(z/v[pivot])).limit_denominator(100000) for z in v]
    den=lcm(*(q.denominator for q in qs))
    a=np.array([q.numerator*(den//q.denominator) for q in qs],dtype=np.int64)
    a//=reduce(gcd,(int(abs(z)) for z in a))
    if np.dot(v,a)<0: a=-a
    d=float(np.dot(v,a)/np.dot(a,a))
    if not any(np.array_equal(a,r) for r in rows): rows.append(a)
    g=next(j for j,r in enumerate(rows) if np.array_equal(a,r))
    groups.append(g); scales.append(d)
K2=np.array(rows)
C2=np.zeros((9,len(rows)))
C2[np.arange(9),groups]=scales
B3=np.column_stack(((s["W3"]@C2)/s["out_scale"][:,None],s["b3"]/s["out_scale"]))
print("K2:\n",K2)
print("C2:\n",C2)
print("normalized output affine weights:\n",B3)
print("rational approximations:")
for r in B3:
    print([str(Fraction(float(v)).limit_denominator(10000)) for v in r])
print("distance from nearest integers:",np.max(np.abs(B3-np.rint(B3))))
np.savez("/work/collapse2.npz",K1=p["K1"],C1=p["C1"],K2=K2,C2=C2,B3=B3)
