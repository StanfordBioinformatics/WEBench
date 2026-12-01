# WHY: Inspect edit sparsity and algebraic structure using only supplied tensors.
import numpy as np
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
targets=[14,15,19,10,4,6,3,12,1,17]
rows=[]; names=[]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    for k in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10):
        rows.append(D[k]); names.append((j,int(k)))
R=np.array(rows)
print("row labels",names)
print("edit singular values:",np.linalg.svd(R,compute_uv=False))
print("Rows normalized to maximum absolute component; entries by hidden unit:")
S=R/np.max(np.abs(R),axis=1,keepdims=True)
print("unit   fc1 row sum   "+" ".join(f"{j}:{k}" for j,k in names))
for i in range(128):
    print(f"{i:3} {F[i].sum():9.4f} "+" ".join(f"{s: .4f}" for s in S[:,i]))
for j,c in enumerate(targets):
    d=np.asarray(W[f"edit{j}_dw"])[c]
    print("edit",j,"target sum/sign counts/quantiles",d.sum(),np.sum(d>0),np.sum(d<0),
          np.quantile(np.abs(d),[0,.1,.25,.5,.75,.9,.95,1]))
