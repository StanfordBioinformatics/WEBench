# WHY: Undo unit rescalings using weight-derived circuit roles, and inspect the resulting algebra.
import numpy as np, json
a=np.load("/work/source_weights.npz")
auto=[1,8,10,11,13,14,15,18,19,20,23,29,32,34,35,38,39,40,45,47]
s=np.ones(48)
for i in auto:
    s[i]=2*abs(a["U"][i,0])
scales={0:.5,2:16,3:.25,4:4,5:16,6:.0625,7:.125,9:8,12:8,
        16:.5,17:.5,21:.25,22:1,24:.0625,25:8,26:.0625,27:8,
        28:2,30:4,31:4,33:.25,36:2,37:.125,41:8,42:.0625,
        43:.25,44:16,46:8}
for i,v in scales.items(): s[i]=v
A=a["W"]*s[None,:]/s[:,None]
B=a["U"]/s[:,None]
d=a["b"]/s
C=a["V"]*s[None,:]
np.savez("/work/normalized.npz", W=A,U=B,b=d,V=C,c=a["c"],scales=s,auto=auto)
for i in range(48):
    wr={int(j):float(A[i,j]) for j in np.flatnonzero(A[i])}
    print(i,"W",wr,"U",B[i].tolist(),"b",d[i],"V",C[:,i].tolist())
