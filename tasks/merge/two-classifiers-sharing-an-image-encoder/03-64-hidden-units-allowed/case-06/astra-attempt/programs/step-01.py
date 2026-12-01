# WHY: Inspect weight signs, inactive units, and matrix ranks to identify exact head-compression opportunities.
import numpy as np
print("Arrays:", sorted(W.keys()))
for name in ["A","B"]:
    U=np.asarray(W[name+"_fc1_w"])
    b=np.asarray(W[name+"_fc1_b"])
    V=np.asarray(W[name+"_fc2_w"])
    pos=(U.min(axis=1)>=0)&(b>=0)
    neg=(U.max(axis=1)<=0)&(b<=0)
    zero=(np.max(np.abs(V),axis=0)==0)
    print(name, "always linear", int(pos.sum()), "always zero",int(neg.sum()),
          "zero output columns",int(zero.sum()),"remaining",int((~pos&~neg&~zero).sum()))
    print("fc1 row norms",np.quantile(np.linalg.norm(U,axis=1),[0,.1,.25,.5,.75,.9,1]))
    print("fc2 column norms",np.quantile(np.linalg.norm(V-V.mean(axis=0),axis=0),[0,.1,.25,.5,.75,.9,1]))
    print("nonlinear indices",np.flatnonzero(~pos&~neg&~zero).tolist())
    print("nonlinear bias range", np.min(b[~pos]),np.max(b[~pos]))
    L=V[:,pos]@U[pos]
    print("linear output rank",np.linalg.matrix_rank(L), "singular values",np.linalg.svd(L,compute_uv=False))
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
