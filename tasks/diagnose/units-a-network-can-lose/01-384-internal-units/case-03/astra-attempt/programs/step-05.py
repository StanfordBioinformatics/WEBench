# WHY: Identify parallel threshold families and inspect candidate inactive second-layer formulas.
import numpy as np, math
from collections import defaultdict
w=np.load("/work/weights.npz"); c=np.load("/work/canonical.npz")
T=c["T"]; Z=c["Z"]; m=len(T)
d=defaultdict(list)
for j,t in enumerate(T):
    a=np.rint(t[:12]*32).astype(np.int64); g=math.gcd(*a)
    if next(v for v in a if v)<0:g=-g
    d[tuple(a//g)].append((j,g/32,t[-1]))
print("parallel families:",len(d))
for v in d.values(): print(v)
Ar=Z[:,m:]+Z[:,:m]@T/2
for j in [9,30,44,71,81,82,118,120,123,128,135,155]:
    print("row",j,"b2",w["b2"][j],"relu +/-",np.sum(Z[j,:m]>0),np.sum(Z[j,:m]<0),
          "abs affine",Ar[j].tolist(),"relu coeff",Z[j,:m].tolist())
print("W1 canonical forms:")
print(T)
np.savez("/work/absform.npz",D=Z[:,:m]/2,A=Ar)
