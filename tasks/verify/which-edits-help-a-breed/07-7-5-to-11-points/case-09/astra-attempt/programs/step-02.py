# WHY: Compare edit coordinates with head-weight structure and test for provably inactive ReLU units.
import numpy as np
B=W["fc1_w"]; a=W["fc1_b"]; A=W["fc2_w"]
D=np.stack([W[f"edit{j}_dw"] for j in range(10)])
e=np.linalg.norm(D,axis=(0,1))
print("idx fc1_bias fc1_min fc1_max fc1_norm fc1_sum fc2_colnorm total_edit_norm")
for k in np.argsort(-e):
    print(k, *np.round([a[k],B[k].min(),B[k].max(),np.linalg.norm(B[k]),
                        B[k].sum(),np.linalg.norm(A[:,k]),e[k]],5))
print("provably dead",np.flatnonzero((B.max(axis=1)<=0)&(a<=0)))
print("fc1 singular values",np.round(np.linalg.svd(B,compute_uv=False),4))
print("edit target pairwise cosine")
classes=[15,19,2,17,16,0,3,14,6,10]
T=np.stack([D[j,c] for j,c in enumerate(classes)])
print(np.round((T@T.T)/np.outer(np.linalg.norm(T,axis=1),np.linalg.norm(T,axis=1)),3))
print("bias dot per changed row")
for j in range(10):
    inds=np.flatnonzero(np.linalg.norm(D[j],axis=1)>1e-10)
    print(j,inds, "D a",D[j,inds]@a,"D positive(a)",D[j,inds]@np.maximum(a,0),
          "D B norm",np.linalg.norm(D[j,inds]@B,axis=1))
