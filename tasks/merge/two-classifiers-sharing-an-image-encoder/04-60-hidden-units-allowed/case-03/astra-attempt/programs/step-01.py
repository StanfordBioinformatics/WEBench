# WHY: Inspect head weights for exact ReLU simplifications on g >= 0; no network is run.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for x in ("A","B"):
    U=np.asarray(W[x+"_fc1_w"])
    b=np.asarray(W[x+"_fc1_b"])
    V=np.asarray(W[x+"_fc2_w"])
    pos=(U.min(axis=1)>=0)&(b>=0)
    neg=(U.max(axis=1)<=0)&(b<=0)
    print(x,"positive",pos.sum(),"negative",neg.sum(),"other",128-pos.sum()-neg.sum())
    print("nonpositive-constrained indices",np.where(~pos)[0])
    print("bias min/max",b.min(),b.max())
    print("nonlinear norms",np.c_[np.where(~pos)[0],np.linalg.norm(U[~pos],axis=1),np.linalg.norm(V[:,~pos]-V[:,~pos].mean(axis=0),axis=0)])
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz",**{k:np.array(v) for k,v in W.items()})
