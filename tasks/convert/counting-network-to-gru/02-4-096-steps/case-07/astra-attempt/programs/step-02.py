# WHY: Apply an exact diagonal change of coordinates to the source weights for structural analysis.
import numpy as np
a=np.load("/work/source_weights.npz")
s=np.array([
.125,1,.25,.5,.125,1,1,16,.5,2,1,.0625,16,.0625,4,.5,
.125,.125,16,4,4,16,.0625,.125,4,4,16,16,4,.0625,4,4,
.0625,4,.125,4,.0625,.0625,.0625,4,4,1,.5,.0625
], dtype=np.float64)
A=a["W"]*s[None,:]/s[:,None]
B=a["U"]/s[:,None]
d=a["b"]/s
C=a["V"]*s[None,:]
np.savez("/work/canonical.npz",W=A,U=B,b=d,V=C,c=a["c"],s=s)
for i in range(44):
    print(i, "U",B[i].tolist(),"b",d[i],"W",[(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])],"V",C[:,i].tolist())
