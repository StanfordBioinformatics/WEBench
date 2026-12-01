# WHY: Inspect weights and identify fc1 units whose ReLU is exactly linear for all nonnegative pooled features.
import numpy as np
print(type(W))
for name in ["A", "B"]:
    U=np.asarray(W[name+"_fc1_w"])
    b=np.asarray(W[name+"_fc1_b"])
    V=np.asarray(W[name+"_fc2_w"])
    nonneg=np.all(U>=0,axis=1)&(b>=0)
    nonpos=np.all(U<=0,axis=1)&(b<=0)
    print(name, "always-active", int(nonneg.sum()), "always-inactive",int(nonpos.sum()))
    print("nonlinear indices",np.where(~nonneg&~nonpos)[0].tolist())
    print("fc1 weight range",U.min(),U.max(),"bias range",b.min(),b.max())
    print("fc2 norms",np.linalg.norm(V,axis=0).min(),np.linalg.norm(V,axis=0).max())
np.savez("/work/source.npz",**{k:np.asarray(v) for k,v in W.items()})
