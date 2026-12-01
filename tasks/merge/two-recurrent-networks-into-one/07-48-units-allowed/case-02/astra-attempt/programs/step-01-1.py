# WHY: Inspect the supplied weight arrays and their linear structure without running a network.
import numpy as np
print(type(W), list(W.keys()))
for name in W:
    a=np.asarray(W[name])
    print(name, a.shape, "range", (a.min(),a.max()), "norm",np.linalg.norm(a),
          "zeros", np.count_nonzero(a==0))
for p in ['A','B']:
    for k in ['W_ih','W_hh','V']:
        a=np.asarray(W[p+'_'+k])
        print(p,k,"singular values",np.round(np.linalg.svd(a,compute_uv=False),7))
np.savez('/work/sources.npz',**{k:np.array(W[k]) for k in W})
