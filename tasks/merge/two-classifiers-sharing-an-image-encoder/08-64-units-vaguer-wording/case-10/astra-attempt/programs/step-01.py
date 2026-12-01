# WHY: Inspect weight-only structure, signs, and ranks to identify exact head simplifications.
import numpy as np
print(type(W))
print(list(W.keys()))
for X in ["A", "B"]:
    w=np.asarray(W[X+"_fc1_w"]); b=np.asarray(W[X+"_fc1_b"])
    v=np.asarray(W[X+"_fc2_w"]); c=np.asarray(W[X+"_fc2_b"])
    print("\nHEAD", X)
    print("fc1 ranges", w.min(), w.max(), "bias", b.min(), b.max())
    print("row norms", np.quantile(np.linalg.norm(w,axis=1),[0,.1,.25,.5,.75,.9,1]))
    print("negative entries per row", np.sum(w<0,axis=1))
    print("biases", b)
    print("all-positive (with bias)",np.flatnonzero((w.min(1)>=0)&(b>=0)))
    print("all-negative (with bias)",np.flatnonzero((w.max(1)<=0)&(b<=0)))
    print("fc1 singular values", np.linalg.svd(np.c_[w,b],compute_uv=False))
    print("fc2 col norm quantiles", np.quantile(np.linalg.norm(v-v.mean(0),axis=0),[0,.1,.5,.9,1]))
