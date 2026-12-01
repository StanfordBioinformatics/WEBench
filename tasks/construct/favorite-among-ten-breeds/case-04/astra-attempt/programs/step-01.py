# WHY: Inspect parameter statistics and spatial structure without evaluating a network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())), "norm",float(np.linalg.norm(a)))
os.makedirs('/work',exist_ok=True)
np.savez('/work/source_weights.npz',**{k:np.asarray(W[k]) for k in W})
for l in range(1,7):
    a=np.asarray(W[f'conv{l}_w'])
    print("spatial energy",l,np.round(np.sqrt((a*a).sum((0,1))),3))
print("subset",W['subset'])
