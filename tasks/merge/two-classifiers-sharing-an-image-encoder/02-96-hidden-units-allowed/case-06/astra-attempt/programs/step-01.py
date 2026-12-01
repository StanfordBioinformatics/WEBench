# WHY: Inspect weight signs and ranks to find exact algebraic reductions; no network is run.
import numpy as np
print("arrays:", sorted(W.keys()))
for name in ["A","B"]:
    U=np.asarray(W[name+"_fc1_w"])
    b=np.asarray(W[name+"_fc1_b"])
    V=np.asarray(W[name+"_fc2_w"])
    pos=(U>=0).all(axis=1)&(b>=0)
    neg=(U<=0).all(axis=1)&(b<=0)
    print(name, "linear nonnegative",pos.sum(),"inactive",neg.sum(),"other",(~(pos|neg)).sum())
    print("linear indices",np.flatnonzero(pos))
    print("bias range",b.min(),b.max())
    print("other negative counts",(U[~(pos|neg)]<0).sum(axis=1))
    print("output matrix rank",np.linalg.matrix_rank(V))
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
