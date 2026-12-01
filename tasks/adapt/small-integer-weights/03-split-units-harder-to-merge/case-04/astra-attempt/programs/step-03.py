# WHY: Recover primitive integer affine directions and merge proportional first-layer units by an algebraic ReLU identity.
import numpy as np
from fractions import Fraction
from math import lcm, gcd
from functools import reduce
s = np.load("/work/source_weights.npz")
np.set_printoptions(precision=12, suppress=True, linewidth=190)
B1 = np.column_stack((s["W1"],s["b1"]))

def primitive(v, maxden=10000):
    pivot = np.flatnonzero(np.abs(v)>1e-12)[0]
    ratios = [Fraction(float(z/v[pivot])).limit_denominator(maxden) for z in v]
    den = lcm(*(q.denominator for q in ratios))
    a = np.array([q.numerator*(den//q.denominator) for q in ratios],dtype=np.int64)
    g = reduce(gcd, (int(abs(z)) for z in a))
    a //= g
    if np.dot(v,a)<0: a=-a
    scale = float(np.dot(v,a)/np.dot(a,a))
    return a,scale,np.max(np.abs(v-scale*a))

rows=[]; groups=[]; scales=[]
for i,v in enumerate(B1):
    a,d,err=primitive(v,127)
    if not any(np.array_equal(a,r) for r in rows): rows.append(a)
    g=next(j for j,r in enumerate(rows) if np.array_equal(a,r))
    groups.append(g); scales.append(d)
    print("layer1",i,"group",g,"direction",a,"scale",d,"residual",err)
K1=np.array(rows)
C1=np.zeros((9,len(rows)))
C1[np.arange(9),groups]=scales
B2=np.column_stack((s["W2"]@C1,s["b2"]))
print("primitive first-layer affine rows:\n",K1)
print("collapsed second-layer affine rows:\n",B2)
for i,v in enumerate(B2):
    a,d,err=primitive(v,100000)
    print("layer2",i,"direction",a,"scale",d,"residual",err)
np.savez("/work/collapse1.npz",K1=K1,C1=C1,B2=B2)
