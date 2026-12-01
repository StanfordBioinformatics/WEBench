# WHY: Inspect only supplied weights to identify provably linear/dead ReLU units and the dimensions needed for an algebraic merge.
import numpy as np
print(type(W))
print(list(W.keys()))
for s in ["A", "B"]:
    w=np.asarray(W[s+"_fc1_w"]); b=np.asarray(W[s+"_fc1_b"])
    v=np.asarray(W[s+"_fc2_w"])
    pos=(w.min(axis=1)>=0)&(b>=0)
    neg=(w.max(axis=1)<=0)&(b<=0)
    print("\nHEAD",s, "positive",pos.sum(),"dead",neg.sum(),"remaining",(~(pos|neg)).sum())
    print("positive indices",np.flatnonzero(pos).tolist())
    rem=np.flatnonzero(~(pos|neg))
    print("remaining indices",rem.tolist())
    for i in rem:
        print(i,"negative weights",np.sum(w[i]<0),"bias",round(float(b[i]),5),
              "w norm",round(float(np.linalg.norm(w[i])),5),
              "centered outgoing norm",round(float(np.linalg.norm(v[:,i]-v[:,i].mean())),5))
