# WHY: Inspect weight signs and ranks to identify exact ReLU simplifications; no network is run.
import numpy as np
print("Arrays:", sorted(W.keys()))
for head in ["A", "B"]:
    U=np.asarray(W[head+"_fc1_w"])
    b=np.asarray(W[head+"_fc1_b"])
    V=np.asarray(W[head+"_fc2_w"])
    positive=np.all(U>=0,axis=1)&(b>=0)
    negative=np.all(U<=0,axis=1)&(b<=0)
    print(head, "always-active:", positive.sum(), "always-inactive:", negative.sum(),
          "other:", (~(positive|negative)).sum())
    print("nonlinear indices:", np.where(~(positive|negative))[0].tolist())
    print("fc1 bias range:", b.min(),b.max())
    print("nonlinear incoming norms:", np.linalg.norm(U[~(positive|negative)],axis=1))
    Vc=V-V.mean(axis=0,keepdims=True)
    L=Vc[:,positive]@U[positive]
    print("centered linear part singular values:",np.linalg.svd(L,compute_uv=False))
