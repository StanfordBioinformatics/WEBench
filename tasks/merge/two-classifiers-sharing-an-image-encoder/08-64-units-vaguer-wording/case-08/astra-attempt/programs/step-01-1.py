# WHY: Inspect supplied weight tensors and sign/rank structure to identify exact head-compression opportunities.
import numpy as np
print(type(W))
print(list(W.keys()))
for prefix in ("A", "B"):
    U = np.asarray(W[prefix+"_fc1_w"])
    b = np.asarray(W[prefix+"_fc1_b"])
    V = np.asarray(W[prefix+"_fc2_w"])
    c = np.asarray(W[prefix+"_fc2_b"])
    print("\nHEAD", prefix)
    print("fc1 norms", np.quantile(np.linalg.norm(U,axis=1),[0,.1,.25,.5,.75,.9,1]))
    print("bias",np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
    print("negative weights/row",np.unique((U<0).sum(axis=1),return_counts=True))
    print("all-positive w,b",np.flatnonzero((U.min(axis=1)>=0)&(b>=0)))
    print("all-negative w,b",np.flatnonzero((U.max(axis=1)<=0)&(b<=0)))
    print("fc1 singular values", np.linalg.svd(np.column_stack([U,b]), compute_uv=False))
    print("fc2 norm per hidden unit",np.quantile(np.linalg.norm(V-V.mean(axis=0),axis=0),[0,.1,.25,.5,.75,.9,1]))
    print("fc2 bias",c)
