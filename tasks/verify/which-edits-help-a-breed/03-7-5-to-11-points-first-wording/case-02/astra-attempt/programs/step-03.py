# WHY: Characterize edit sparsity, shared directions, and algebraic projections onto head weights.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
F=np.asarray(W["fc2_w"])
cs=[3,8,14,10,12,6,11,5,9,2]
rows=[]; names=[]
for j,c in enumerate(cs):
    E=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(E,axis=1)):
        d=E[r]
        rows.append(d/np.linalg.norm(d)); names.append((j,int(r)))
        print("edit,row",j,r,"abs quantiles",np.quantile(np.abs(d),[0,.1,.25,.5,.75,.9,.95,1]))
        print("normalized coordinates",np.round(d/np.linalg.norm(d),4))
        print("dot fc1 bias, row sum, pos row sum, fc2 col mean",d@a,d@A.sum(axis=1),d@np.maximum(A.sum(axis=1),0),d@F.mean(axis=0))
R=np.stack(rows)
print("row names",names)
print("SVD of normalized edit rows",np.linalg.svd(R,compute_uv=False))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False)[::8])
for k in range(1,7):
    C=np.asarray(W[f"conv{k}_w"]); cb=np.asarray(W[f"conv{k}_b"])
    print("conv",k,"weight mean/std",C.mean(),C.std(),"bias min/max/mean/std",cb.min(),cb.max(),cb.mean(),cb.std())
print("attn_q",W["attn_q"])
