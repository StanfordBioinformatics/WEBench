# WHY: Undo the power-of-two scaling and inspect component equations, using weights only.
import numpy as np
D=np.load("/work/source_weights.npz")
A,U,b,V,c=[D[k] for k in ["W","U","b","V","c"]]
auto=np.flatnonzero(U[:,0])
s=np.zeros(48)
s[auto]=2*np.abs(U[auto,0])
scales={0:.5,2:16,3:.25,4:4,5:16,6:1/16,7:1/8,9:8,
        12:8,16:.5,17:.5,21:.25,22:1,24:1/16,25:8,26:1/16,
        27:8,28:2,30:4,31:4,33:.25,36:2,37:1/8,
        41:8,42:1/16,43:.25,44:16,46:8}
for i,v in scales.items(): s[i]=v
assert np.all(s>0)
An=A*s[None,:]/s[:,None]
Un=U/s[:,None]; bn=b/s; Vn=V*s[None,:]
for i in range(48):
    print(i, "b",bn[i], "U",Un[i].tolist(),
          "rec",[(int(j),float(An[i,j])) for j in np.flatnonzero(An[i])],
          "out",Vn[:,i].tolist())
np.savez("/work/normalized.npz",W=An,U=Un,b=bn,V=Vn,c=c,scale=s,auto=auto)
