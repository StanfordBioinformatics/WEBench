# WHY: Normalize source units using scales inferred algebraically from their weights; no network execution.
import numpy as np
a=dict(np.load("/work/source_weights.npz"))
s=np.ones(48)
auto=np.flatnonzero(np.any(a["U"][:,:2]!=0,axis=1))
s[auto]=2*np.max(np.abs(a["U"][auto,:2]),axis=1)
scales={0:16,1:1/16,2:8,3:8,5:8,6:8,7:16,9:4,10:.5,
        13:8,14:1,15:.125,18:.5,19:.25,20:2,21:4,24:4,
        26:16,27:4,28:1,30:16,32:1,33:.125,34:8,36:.5,
        37:.125,38:.0625,41:.25,42:8,43:.5,44:2,47:2}
for i,v in scales.items():s[i]=v
A=a["W"]*s[None,:]/s[:,None]
B=a["U"]/s[:,None]
b=a["b"]/s
C=a["V"]*s[None,:]
np.savez("/work/canonical.npz",W=A,U=B,b=b,V=C,c=a["c"],s=s,auto=auto)
for i in range(48):
    print(i, "U", B[i].tolist(), "b", b[i],
          "W",[(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])],
          "V",C[:,i].tolist())
print("Automaton indices:",auto)
