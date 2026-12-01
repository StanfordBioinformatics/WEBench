# WHY: Inspect only supplied weights for constrained, duplicate, or linearizable fc1 units.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ["A", "B"]:
    U=np.asarray(W[name+"_fc1_w"])
    b=np.asarray(W[name+"_fc1_b"])
    V=np.asarray(W[name+"_fc2_w"])
    Z=np.c_[U,b]
    norms=np.linalg.norm(Z,axis=1)
    C=(Z@Z.T)/np.outer(norms,norms)
    np.fill_diagonal(C,0)
    print("\nHEAD",name)
    print("U min/max",U.min(),U.max(),"b min/max",b.min(),b.max())
    print("positive/negative rows",np.where(np.all(U>=0,axis=1))[0],np.where(np.all(U<=0,axis=1))[0])
    print("norm quantiles",np.quantile(norms,[0,.1,.25,.5,.75,.9,1]))
    print("near-parallel pairs",np.sum(C>0.99999)//2,"opposite",np.sum(C<-.99999)//2)
    print("maximum correlation quantiles",np.quantile(C.max(axis=1),[0,.25,.5,.75,.9,1]))
    print("augmented singular values",np.linalg.svd(Z,compute_uv=False))
    print("outgoing centered column norms",np.linalg.norm(V-V.mean(axis=0),axis=0))
