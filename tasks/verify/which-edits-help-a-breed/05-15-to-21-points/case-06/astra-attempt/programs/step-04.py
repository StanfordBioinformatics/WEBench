# WHY: Compare edit coordinates and weight correlations to separate shared structure from class-specific changes.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
cs=[14,15,19,10,4,6,3,12,1,17]
rows=[]; names=[]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        rows.append(D[r]); names.append((j,int(r)))
V=np.array(rows)
N=V/np.linalg.norm(V,axis=1,keepdims=True)
print("edited rows:",names)
print("edit row cosine matrix:\n",np.round(N@N.T,3))
print("singular values normalized edits:",np.round(np.linalg.svd(N,compute_uv=False),4))
T=np.array([W[f"edit{j}_dw"][c] for j,c in enumerate(cs)])
T=T/np.linalg.norm(T,axis=1,keepdims=True)
print("col: i, fc1 sum, fc1 bias, fc2 norm, normalized target edit0..9")
for k in range(128):
    print(k,round(A[k].sum(),3),round(b[k],3),round(np.linalg.norm(F[:,k]),3),
          np.round(T[:,k],3).tolist())
np.savez("/work/weight_stats.npz",V=V,names=np.array(names),T=T)
