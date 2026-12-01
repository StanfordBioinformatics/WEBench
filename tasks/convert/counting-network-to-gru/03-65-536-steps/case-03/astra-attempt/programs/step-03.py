# WHY: Undo the power-of-two rescaling algebraically and display the reduced source equations.
import numpy as np
a=np.load("/work/source_weights.npz")
W,U,b,V,c=(a[k] for k in ("W","U","b","V","c"))
auto=np.flatnonzero(U[:,0])
s=np.ones(50)
s[auto]=2*np.abs(U[auto,0])
scales={0:.25,3:8,4:16,7:16,8:2,9:.0625,10:1,11:.0625,
        12:4,13:.0625,14:.0625,15:1,16:16,18:.125,19:2,20:4,
        23:16,24:2,29:4,30:.25,33:16,35:1,37:.5,39:1,40:.25,
        41:4,44:.0625,46:4,47:.125,48:8}
for i,v in scales.items(): s[i]=v
A=W*s[None,:]/s[:,None]
B=U/s[:,None]; d=b/s; O=V*s[None,:]
np.savez("/work/normalized.npz", A=A,B=B,d=d,O=O,c=c,s=s,auto=auto)
print("automaton indices",auto.tolist())
for i in range(50):
    print(i,"A",[(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])],
          "B",B[i].tolist(),"d",d[i],"O",O[:,i].tolist())
