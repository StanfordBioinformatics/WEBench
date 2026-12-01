# WHY: Inspect weight shapes, scales, and structural redundancy using weights only.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print("Keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", float(a.min()), float(a.max()),
          "norm", float(np.linalg.norm(a)), "zeros", int(np.sum(a == 0)))
np.savez('/work/sources.npz', **{k: np.asarray(W[k]) for k in W})
for p in ['A','B']:
    print("\n",p)
    for name in ['W_ih','W_hh','V']:
        a=np.asarray(W[p+'_'+name])
        s=np.linalg.svd(a, compute_uv=False)
        print(name, "singular values", np.round(s,5))
    for name in ['W_ih','W_hh','b_ih','b_hh']:
        a=np.asarray(W[p+'_'+name]).reshape(3,64,-1)
        print(name,"gate norms", np.linalg.norm(a,axis=(1,2)))
