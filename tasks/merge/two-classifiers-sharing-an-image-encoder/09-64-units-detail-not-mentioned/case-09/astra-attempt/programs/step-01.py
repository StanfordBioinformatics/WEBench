# WHY: Inspect only supplied weight tensors to guide an algebraic compression design.
import numpy as np
print("Available arrays:", list(W.keys()))
for name in ["A","B"]:
    U=np.asarray(W[name+"_fc1_w"])
    b=np.asarray(W[name+"_fc1_b"])
    V=np.asarray(W[name+"_fc2_w"])
    Vc=V-V.mean(axis=0,keepdims=True)
    print("\nHEAD",name)
    for nm,x in [("fc1_w",U),("fc1_b",b),("fc2_w",V),("fc2_b",W[name+"_fc2_b"])]:
        print(nm,"range",x.min(),x.max(),"mean/std",x.mean(),x.std())
    print("fc1 row norm quantiles",np.quantile(np.linalg.norm(U,axis=1),[0,.1,.25,.5,.75,.9,1]))
    print("bias quantiles",np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
    print("row sums quantiles",np.quantile(U.sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
    print("positive fraction quantiles",np.quantile((U>0).mean(axis=1),[0,.1,.5,.9,1]))
    print("centered fc2 col norm quantiles",np.quantile(np.linalg.norm(Vc,axis=0),[0,.1,.25,.5,.75,.9,1]))
    print("globally nonpositive rows",np.flatnonzero((U<=0).all(axis=1)&(b<=0)))
    print("globally nonnegative rows",np.flatnonzero((U>=0).all(axis=1)&(b>=0)))
    print("fc1 singular values",np.round(np.linalg.svd(U,compute_uv=False)[:24],3))
U=np.concatenate([np.column_stack([W[n+"_fc1_w"],W[n+"_fc1_b"]]) for n in ["A","B"]])
Un=U/np.linalg.norm(U,axis=1,keepdims=True)
C=Un@Un.T
np.fill_diagonal(C,-2)
print("\nNearest signed cosine quantiles",np.quantile(C.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("Cross-head nearest cosine",np.quantile(C[:128,128:].max(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("Nearest absolute cosine",np.quantile(np.maximum(C,-C-4*np.eye(256)).max(axis=1),[0,.1,.25,.5,.75,.9,1]))
for nm in ["trunk_conv6_b","trunk_attn_q"]:
    a=W[nm]
    print(nm,"range",a.min(),a.max(),"mean/std",a.mean(),a.std())
