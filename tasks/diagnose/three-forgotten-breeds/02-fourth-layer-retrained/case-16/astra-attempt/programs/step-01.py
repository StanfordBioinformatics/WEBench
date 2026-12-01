# WHY: Inspect the supplied tensors and save a local weight-only analysis copy.
import numpy as np, os
print(type(W), list(W.keys()))
np.savez('/work/weights.npz', **{k: np.asarray(v) for k,v in W.items()})
for k,v in W.items():
    v=np.asarray(v)
    print(k, v.shape, "mean/std/min/max", np.round([v.mean(),v.std(),v.min(),v.max()],5))
print("biases")
for k in ['conv3_b','conv4_b','conv5_b','conv6_b','fc1_b','fc2_b']:
    print(k, np.round(W[k],4))
