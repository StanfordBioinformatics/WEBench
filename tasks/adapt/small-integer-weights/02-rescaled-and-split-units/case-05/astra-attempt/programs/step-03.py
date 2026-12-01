# WHY: Recover primitive second-layer rows and combine duplicate output columns using weight-only identities.
import numpy as np
from fractions import Fraction
from functools import reduce
from math import gcd,lcm
S=np.load("/work/source_weights.npz")
R=np.load("/work/reduced1.npz")
D=R["D"]
P=[]; t=[]
for row in D:
    p=int(np.argmax(abs(row)))
    ratios=[Fraction(float(x/row[p])).limit_denominator(10000) for x in row]
    den=lcm(*(r.denominator for r in ratios))
    v=np.array([int(r*den) for r in ratios],dtype=np.int64)
    v//=reduce(gcd,map(abs,v))
    if row@v<0: v=-v
    scale=float(row@v/(v@v))
    print("primitive",v,"scale",scale,"residual",max(abs(row-scale*v)))
    P.append(v);t.append(scale)
P=np.array(P);t=np.array(t)
uni=[];groups=[]
for i,v in enumerate(P):
    j=next((j for j,u in enumerate(uni) if np.array_equal(u,v)),None)
    if j is None: uni.append(v);groups.append([i])
    else: groups[j].append(i)
V=np.array(uni)
B3=np.column_stack([S["W3"][:,g]@t[g] for g in groups])/S["out_scale"][:,None]
b3=S["b3"]/S["out_scale"]
np.set_printoptions(precision=14,suppress=True,linewidth=180)
print("groups",groups)
print("A2_aug",V)
print("effective A3",B3)
print("rational A3",[[str(Fraction(float(x)).limit_denominator(10000)) for x in row] for row in B3])
print("a3",b3)
np.savez("/work/reduced2.npz",U=R["U"],V=V,B3=B3,b3=b3,t=t,groups=np.array([next(j for j,g in enumerate(groups) if i in g) for i in range(len(t))]))
