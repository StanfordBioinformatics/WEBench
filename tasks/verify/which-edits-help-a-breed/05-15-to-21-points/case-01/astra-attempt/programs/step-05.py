# WHY: Identify sparse edit components and class-weight alignments using only supplied weights.
import numpy as np
F=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); A=np.asarray(W["fc2_w"])
cs=[8,17,3,15,19,14,18,1,16,2]
R=np.load("/work/edit_structure.npz")["R"]
common=np.flatnonzero(np.sum(np.abs(R)>.015,axis=0)>=12)
print("Coordinates changed substantially in >=12 of 15 rows:", common)
print("fc1 row sums there:",np.round(F[common].sum(axis=1),3))
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    inds=np.flatnonzero(np.abs(D[c])>.015)
    print("\nEDIT",j,"target",c,"substantial coordinates",len(inds))
    for k in inds:
        others=[(int(t),round(float(D[t,k]),5)) for t in np.flatnonzero(np.abs(D[:,k])>.01) if t!=c]
        print(k,"d",round(float(D[c,k]),6),"common",int(k in common),
              "Fsum",round(F[k].sum(),3),"Wc",round(A[c,k],4),
              "relativeWc",round(A[c,k]-A[:,k].mean(),4),
              "other",others)
