# WHY: Symbolically collapse proportional first-layer forms using an exact ReLU identity.
import numpy as np
from collections import defaultdict, Counter
from functools import reduce
from math import gcd
d=np.load("/work/source_arrays.npz")
Z=np.rint(np.c_[d["W1"],d["b1"]]*64).astype(np.int64)
keys={}; gi=[]; signs=[]; scales=[]; members=[]
for i,z in enumerate(Z):
    s=reduce(gcd,map(int,abs(z)),0)
    k=z//s
    sg=int(np.sign(k[np.flatnonzero(k)[0]]))
    k=k*sg
    kt=tuple(k)
    if kt not in keys:
        keys[kt]=len(keys);members.append([])
    g=keys[kt];members[g].append(i)
    gi.append(g);signs.append(sg);scales.append(s)
gi=np.array(gi);signs=np.array(signs);scales=np.array(scales)
base=np.array(list(keys))/64.
C=d["W2"]; c=d["b2"]
P=np.zeros((768,len(keys)));N=P.copy()
for i in range(768):
    if signs[i]>0:P[:,gi[i]]+=C[:,i]*scales[i]
    else:N[:,gi[i]]+=C[:,i]*scales[i]
R=P+N
D=-N@base
D[:,-1]+=c
print("Unsigned first-layer forms",len(keys),"multiplicities",Counter(map(len,members)))
print("scale counts",Counter(scales))
print("Second-layer residual nonzero row counts",Counter(np.count_nonzero(R,axis=1)))
print("Second-layer affine nonzero row counts",Counter(np.count_nonzero(D,axis=1)))
print("R magnitude",np.max(abs(R)),"D magnitude",np.max(abs(D)))
print("R nonzero columns",np.flatnonzero(np.any(R!=0,axis=0)).tolist())
print("First 10 D rows",D[:10])
print("Rows with residuals",np.flatnonzero(np.any(R!=0,axis=1)).tolist())
np.savez("/work/canonical.npz",base=base,gi=gi,signs=signs,scales=scales,R=R,D=D,P=P,N=N)
