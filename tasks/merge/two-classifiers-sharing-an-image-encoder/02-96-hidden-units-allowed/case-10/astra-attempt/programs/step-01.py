# WHY: Inspect weight signs and ranks to identify exact, domain-valid head simplifications; no network is run.
import numpy as np
print(type(W))
for head in ["A", "B"]:
    U=np.asarray(W[head+"_fc1_w"])
    b=np.asarray(W[head+"_fc1_b"])
    V=np.asarray(W[head+"_fc2_w"])
    pos=(U.min(axis=1)>=0)&(b>=0)
    neg=(U.max(axis=1)<=0)&(b<=0)
    print(head, "affine units:",np.flatnonzero(pos).tolist())
    print(head, "counts: affine",pos.sum(),"always zero",neg.sum(),"other", (~(pos|neg)).sum())
    print("fc1 range",U.min(),U.max(),"bias range",b.min(),b.max())
    print("fc2 range",V.min(),V.max())
    print("singular values of affine contribution:",np.linalg.svd(V[:,pos]@U[pos],compute_uv=False))
