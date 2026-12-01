# WHY: Compare edit coordinates with head-weight structure and identify any provably inactive ReLU units.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
targets=[16,19,14,17,15,12,0,2,11,13]
V=[]; names=[]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-12):
        V.append(D[r]);names.append(f"{j}:{r}")
V=np.array(V)
print("fc1 singular values:",np.round(np.linalg.svd(A,compute_uv=False)[::8],5))
dead=(A.max(axis=1)<=0)&(b<=0)
print("provably dead indices",np.flatnonzero(dead))
print("fc1 row positive-count range",np.min(np.sum(A>0,axis=1)),np.max(np.sum(A>0,axis=1)))
print("fc1 col norms", np.round(np.linalg.norm(A,axis=0),3))
print("edit-vector cosine similarity; order",names)
print(np.round((V@V.T)/np.outer(np.linalg.norm(V,axis=1),np.linalg.norm(V,axis=1)),3))
print("coordinates: idx, fc1_bias, fc1_row_norm, fc1_row_mean, fc1_row_max, fc2_col_norm, edits")
for k in range(128):
    print(k,*np.round([b[k],np.linalg.norm(A[k]),A[k].mean(),A[k].max(),np.linalg.norm(F[:,k])],4),
          np.round(V[:,k],4).tolist())
