# WHY: Recover primitive first-layer integer directions and merge proportional units using ReLU homogeneity.
import numpy as np
from fractions import Fraction
from functools import reduce
from math import gcd, lcm
S=np.load("/work/source_weights.npz")
C=np.column_stack((S["W1"],S["b1"]))
P=[]
s=[]
for row in C:
    p=int(np.argmax(np.abs(row)))
    ratios=[Fraction(float(t/row[p])).limit_denominator(10000) for t in row]
    den=lcm(*(r.denominator for r in ratios))
    v=np.array([int(r*den) for r in ratios],dtype=np.int64)
    v//=reduce(gcd,map(abs,v))
    if np.dot(row,v)<0: v=-v
    scale=float(row@v/(v@v))
    print("primitive",v,"scale",scale,"residual",np.max(abs(row-scale*v)))
    P.append(v); s.append(scale)
P=np.array(P); s=np.array(s)
uni=[]; groups=[]
for i,v in enumerate(P):
    match=next((j for j,u in enumerate(uni) if np.array_equal(u,v)),None)
    if match is None:
        uni.append(v); groups.append([i])
    else: groups[match].append(i)
U=np.array(uni)
B2=np.column_stack([S["W2"][:,g]@s[g] for g in groups])
D=np.column_stack((B2,S["b2"]))
np.set_printoptions(precision=12,suppress=True,linewidth=180)
print("groups",groups)
print("A1_aug",U)
print("effective second augmented rows",D)
print("normalized by largest entry")
print(D/np.max(abs(D),axis=1,keepdims=True))
print("output bias divided by out_scale",S["b3"]/S["out_scale"])
np.savez("/work/reduced1.npz",U=U,scales=s,B2=B2,b2=S["b2"],D=D)
