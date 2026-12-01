# WHY: Identify coherent edits on strong class features and exact paired-row structure.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=160)
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
targets=[16,19,14,17,15,12,0,2,11,13]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    ix=np.argsort(F[c])[-15:][::-1]
    print("\nEDIT",j,"TARGET",c)
    print("top target features: index, F, d, fc1 row sum")
    print(np.stack((ix,F[c,ix],d[ix],A.sum(axis=1)[ix]),axis=1))
    nz=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    if len(nz)==2:
        r=nz[nz!=c][0]
        eq=np.flatnonzero((np.abs(d+D[r])<1e-12)&(np.abs(d)>.005))
        print("exact opposing coordinates against",r,":",eq)
        print("target changes",d[eq])
    if j>=7:
        ix=np.flatnonzero((np.abs(d)>=.01)&(F[c]<=.08))
        print("other non-small coordinates: index,F,d")
        print(np.stack((ix,F[c,ix],d[ix]),axis=1))
