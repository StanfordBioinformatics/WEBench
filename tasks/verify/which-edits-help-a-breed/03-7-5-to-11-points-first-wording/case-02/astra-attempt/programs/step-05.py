# WHY: Compare sparse edit coordinates against the named class's classifier weights and fc1 row statistics.
import numpy as np
A=np.asarray(W["fc1_w"]); F=np.asarray(W["fc2_w"])
F=F-F.mean(axis=0)
cs=[3,8,14,10,12,6,11,5,9,2]
for j,c in enumerate(cs):
    E=np.asarray(W[f"edit{j}_dw"]); d=E[c]
    print("\nEDIT",j,"class",c,"coordinate, target edit, rival edit, class weight, fc1 row sum")
    rivals=[r for r in np.flatnonzero(np.linalg.norm(E,axis=1)) if r!=c]
    r=rivals[0] if rivals else c
    for i in np.flatnonzero(np.max(np.abs(E),axis=0)>.004):
        print("%3d %9.4f %9.4f %8.4f %8.3f"%(i,d[i],E[r,i] if rivals else 0,F[c,i],A[i].sum()))
