# WHY: Inspect signs and ranks of supplied weights to find exact head-compression opportunities.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ["A", "B"]:
    U=np.asarray(W[name+"_fc1_w"]); b=np.asarray(W[name+"_fc1_b"])
    V=np.asarray(W[name+"_fc2_w"]); c=np.asarray(W[name+"_fc2_b"])
    pos=(U.min(axis=1)>=0)&(b>=0)
    neg=(U.max(axis=1)<=0)&(b<=0)
    print(name, "always-linear", int(pos.sum()), "always-zero",int(neg.sum()),
          "other",int((~(pos|neg)).sum()))
    print("linear indices",np.where(pos)[0].tolist())
    print("other indices",np.where(~(pos|neg))[0].tolist())
    print("bias range", b.min(), b.max(), "weight range", U.min(),U.max())
    print("out norm range",np.linalg.norm(V-V.mean(axis=0),axis=0).min(),
          np.linalg.norm(V-V.mean(axis=0),axis=0).max())
    print("linear map singular values",np.linalg.svd((V-V.mean(axis=0))[:,pos]@U[pos],compute_uv=False))
