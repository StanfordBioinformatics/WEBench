# WHY: Compare edits with incoming-weight statistics and identify shared weight-space structure.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A,a,F = W["fc1_w"],W["fc1_b"],W["fc2_w"]
C=[3,8,14,10,12,6,11,5,9,2]
V=np.stack([W[f"edit{j}_dw"][c] for j,c in enumerate(C)])
print("unit fc1_sum fc1_possum fc1_negsum fc1_bias fc2_sum | target edit coefficients")
for k in range(128):
    print(f"{k:3d} {A[k].sum():8.3f} {np.maximum(A[k],0).sum():8.3f} {np.minimum(A[k],0).sum():8.3f} {a[k]:7.3f} {F[:,k].sum():7.3f} |",
          " ".join(f"{v:8.3f}" for v in V[:,k]))
print("edit cosine matrix",V@V.T/np.outer(np.linalg.norm(V,axis=1),np.linalg.norm(V,axis=1)))
print("conv6 bias",W["conv6_b"])
print("conv6 row weight sums",W["conv6_w"].sum(axis=(1,2,3)))
print("conv6 row weight norms",np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1))
print("fc1 row sum correlation with head-column norms",np.corrcoef(A.sum(axis=1),np.linalg.norm(F,axis=0))[0,1])
