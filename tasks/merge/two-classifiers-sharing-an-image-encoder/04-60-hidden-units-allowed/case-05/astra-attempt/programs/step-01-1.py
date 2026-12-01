# WHY: Inspect weight signs and ranks to find exact algebraic head simplifications.
import numpy as np
print(type(W))
for p in ["A", "B"]:
    U=np.asarray(W[p+"_fc1_w"])
    b=np.asarray(W[p+"_fc1_b"])
    V=np.asarray(W[p+"_fc2_w"])
    pos=(U.min(axis=1)>=0)&(b>=0)
    neg=(U.max(axis=1)<=0)&(b<=0)
    rest=~(pos|neg)
    print(p, "linear",pos.sum(),"inactive",neg.sum(),"other",rest.sum())
    print("other indices", np.flatnonzero(rest))
    print("bias range",b.min(),b.max())
    print("fc1 row norms",np.quantile(np.linalg.norm(U,axis=1),[0,.1,.5,.9,1]))
    print("fc2 column norms",np.quantile(np.linalg.norm(V-V.mean(axis=0),axis=0),[0,.1,.5,.9,1]))
    print("linear contribution singular values",np.linalg.svd((V-V.mean(axis=0))[:,pos]@U[pos],compute_uv=False))
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
