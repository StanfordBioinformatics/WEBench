# WHY: Identify shared and sparse algebraic components of the edit matrices using weight decompositions only.
import numpy as np
Z=np.load("/work/weights.npz")
cs=[15,19,2,17,16,0,3,14,6,10]
rows=[]; labels=[]
for j,c in enumerate(cs):
    D=Z[f"edit{j}_dw"]
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-12):
        rows.append(D[r]); labels.append((j,r))
R=np.stack(rows)
np.set_printoptions(precision=7,suppress=True,linewidth=190)
small=np.flatnonzero(np.max(np.abs(R),axis=0)<0.02)
print("labels",labels)
print("small coords",small)
print("small coord values transposed (coordinate x edit-row)")
print(R[:,small].T)
u,s,v=np.linalg.svd(R[:,small],full_matrices=False)
print("small singular values",s)
print("first left direction",u[:,0]*s[0])
print("all row singulars",np.linalg.svd(R,compute_uv=False))
print("per row sums",R.sum(1))
print("per row norms",np.linalg.norm(R,axis=1))
print("weight/bias FC2 at small coords")
print(Z["fc2_w"][:,small].mean(0))
print("all target-row coordinates")
print(np.stack([Z[f"edit{j}_dw"][c] for j,c in enumerate(cs)]).T)
np.savez("/work/editrows.npz",R=R,labels=np.array(labels),small=small)
