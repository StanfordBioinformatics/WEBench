# WHY: Normalize the source's power-of-two rescalings using its weight structure;
# this is a change of coordinates on weights, not a network evaluation.
import numpy as np
a=np.load("/work/source_weights.npz")
s=np.ones(40)
vals={
0:1/16,1:4,2:1/8,3:8,4:8,5:2,6:1/4,7:1/8,8:1,
9:1/8,10:1,11:1/4,12:2,13:8,14:1/16,15:2,16:1,
17:1/8,18:8,19:1,20:16,21:4,22:1/2,23:1/4,24:1/8,
25:16,26:2,27:1/8,28:8,29:1/8,30:1/8,31:1/8,
32:4,33:1/4,34:16,35:1,36:1/16,37:2,38:8,39:1/16}
for i,v in vals.items(): s[i]=v
A=a["W"]*s[None,:]/s[:,None]
B=a["U"]/s[:,None]
d=a["b"]/s
C=a["V"]*s[None,:]
np.savez("/work/normalized.npz", W=A,U=B,b=d,V=C,c=a["c"],scales=s)
for i in range(40):
    print(i,"bias",d[i],"input",B[i].tolist(),
          "recurrent",[(int(j),A[i,j]) for j in np.flatnonzero(A[i])],
          "output",C[:,i].tolist())
