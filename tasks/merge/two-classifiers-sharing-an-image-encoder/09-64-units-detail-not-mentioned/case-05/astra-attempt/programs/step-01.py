# WHY: Inspect supplied weight tensors and head redundancy using only weights.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for prefix in ["A", "B"]:
    U=np.asarray(W[prefix+"_fc1_w"])
    b=np.asarray(W[prefix+"_fc1_b"])
    V=np.asarray(W[prefix+"_fc2_w"])
    c=np.asarray(W[prefix+"_fc2_b"])
    Vc=V-V.mean(axis=0)
    print("\nHEAD",prefix)
    for name,x in [("fc1_w",U),("fc1_b",b),("fc2_w",V),("fc2_b",c)]:
        print(name,x.shape,"min/max",x.min(),x.max(),"norm",np.linalg.norm(x))
    print("incoming norm quantiles",np.quantile(np.linalg.norm(U,axis=1),[0,.1,.25,.5,.75,.9,1]))
    print("outgoing centered norm quantiles",np.quantile(np.linalg.norm(Vc,axis=0),[0,.1,.25,.5,.75,.9,1]))
    print("positive incoming counts",np.quantile((U>0).sum(1),[0,.1,.25,.5,.75,.9,1]))
    print("incoming row sums quantiles",np.quantile(U.sum(1),[0,.1,.25,.5,.75,.9,1]))
    print("fc1 singular values",np.linalg.svd(U,compute_uv=False)[:32])
    Un=np.c_[U,b]
    Un/=np.linalg.norm(Un,axis=1,keepdims=True)
    C=Un@Un.T
    np.fill_diagonal(C,-1)
    print("best cosines",np.quantile(C.max(1),[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/source_weights.npz",**{k:np.asarray(v) for k,v in W.items()})
