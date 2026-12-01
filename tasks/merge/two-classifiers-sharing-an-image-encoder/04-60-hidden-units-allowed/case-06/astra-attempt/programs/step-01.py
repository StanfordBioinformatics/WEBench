# WHY: Inspect weight shapes and sign constraints to identify exact linear and dead ReLU units.
import numpy as np
print(type(W))
print(list(W.keys()))
for p in ["A", "B"]:
    w=np.asarray(W[p+"_fc1_w"]); b=np.asarray(W[p+"_fc1_b"])
    v=np.asarray(W[p+"_fc2_w"])
    positive=np.all(w>=0,axis=1)&(b>=0)
    negative=np.all(w<=0,axis=1)&(b<=0)
    print(p, "positive", positive.sum(), "dead", negative.sum(), "other", (~(positive|negative)).sum())
    print("positive indices", np.flatnonzero(positive))
    print("row negative count distribution", np.unique((w<0).sum(axis=1),return_counts=True))
    print("bias range", b.min(), b.max(), "weight range", w.min(), w.max())
    print("output norm percentiles", np.percentile(np.linalg.norm(v-v.mean(0),axis=0),[0,10,25,50,75,90,100]))
