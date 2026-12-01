# WHY: Inspect only weight tensors to count provably linear or inactive units.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ("A", "B"):
    w=np.asarray(W[name+"_fc1_w"])
    b=np.asarray(W[name+"_fc1_b"])
    v=np.asarray(W[name+"_fc2_w"])
    pos=(w.min(axis=1)>=0)&(b>=0)
    neg=(w.max(axis=1)<=0)&(b<=0)
    print(name, "positive", np.count_nonzero(pos), "negative", np.count_nonzero(neg),
          "other", np.count_nonzero(~(pos|neg)))
    print("positive indices",np.flatnonzero(pos).tolist())
    print("ranges w,b,v", (w.min(),w.max()),(b.min(),b.max()),(v.min(),v.max()))
    print("nonpositive incoming counts",np.sum(w<0,axis=1).tolist())
