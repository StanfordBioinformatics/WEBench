# WHY: Inspect weight shapes and identify fc1 units guaranteed active for every nonnegative pooled feature vector.
import numpy as np
print(type(W))
print(sorted(W.keys()))
for name in ["A","B"]:
    U=np.asarray(W[name+"_fc1_w"])
    b=np.asarray(W[name+"_fc1_b"])
    V=np.asarray(W[name+"_fc2_w"])
    pos=(U.min(axis=1)>=0)&(b>=0)
    dead=(U.max(axis=1)<=0)&(b<=0)
    print(name, "shapes", U.shape,V.shape)
    print("guaranteed active", int(pos.sum()), "dead",int(dead.sum()),"remaining",int((~pos&~dead).sum()))
    print("active indices",np.flatnonzero(pos))
    print("other indices",np.flatnonzero(~pos&~dead))
    print("bias ranges",b.min(),b.max(),"fc1 range",U.min(),U.max())
    print("other negative weight counts", (U[~pos]<0).sum(axis=1))
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
