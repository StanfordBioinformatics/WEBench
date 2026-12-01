# WHY: Inspect source tensor shapes and weight statistics without evaluating a network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W.keys():
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())))
np.savez('/work/source_weights.npz', **{k:np.asarray(W[k]) for k in W.keys()})
print(os.listdir('/work'))
