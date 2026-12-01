# WHY: Inspect source weights for always-active/inactive units and algebraic redundancy; no network is run.
import numpy as np
print(type(W))
print(list(W.keys()))
for X in ["A", "B"]:
    U=np.asarray(W[X+"_fc1_w"])
    b=np.asarray(W[X+"_fc1_b"])
    V=np.asarray(W[X+"_fc2_w"])
    pos=(U.min(axis=1)>=0)&(b>=0)
    neg=(U.max(axis=1)<=0)&(b<=0)
    print(X, "nonnegative/always linear:", int(pos.sum()), "nonpositive/dead:", int(neg.sum()))
    print("mixed indices:", np.flatnonzero(~(pos|neg)))
    print("fc1 weight range", U.min(), U.max(), "bias range", b.min(), b.max())
    print("negative weight counts:", np.unique((U<0).sum(axis=1),return_counts=True))
    print("centered fc2 column norms for mixed:", np.linalg.norm((V-V.mean(axis=0))[...,~(pos|neg)],axis=0))
    print("centered affine singular values:", np.linalg.svd((V-V.mean(axis=0))[:,pos]@np.column_stack([U[pos],b[pos]]),compute_uv=False))
