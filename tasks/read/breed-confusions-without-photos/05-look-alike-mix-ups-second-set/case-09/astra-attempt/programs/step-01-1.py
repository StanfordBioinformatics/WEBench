# WHY: Inspect supplied weights and head similarities for structure relevant to the confusion map.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std",float(a.mean()),float(a.std()))
F=np.asarray(W['fc2_w'])
print("fc2 bias:", W['fc2_b'])
print("fc2 row norms:",np.linalg.norm(F,axis=1))
print("fc2 cosine:\n",np.round(F@F.T/(np.linalg.norm(F,axis=1)[:,None]*np.linalg.norm(F,axis=1)[None,:]),3))
print("fc1 singular values:",np.round(np.linalg.svd(W['fc1_w'],compute_uv=False)[::8],3))
np.savez('/work/weights_copy.npz',**{k: np.asarray(W[k]) for k in W})
