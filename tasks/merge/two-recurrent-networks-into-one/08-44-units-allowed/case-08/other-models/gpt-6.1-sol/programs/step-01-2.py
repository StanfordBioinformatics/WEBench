# WHY: Inspect the supplied weights and their weight-only rank structure before choosing a merge design.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W.keys():
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(a.min()), float(a.max()),
          "norm", float(np.linalg.norm(a)))
np.savez('/work/sources.npz', **{k: np.asarray(W[k]) for k in W.keys()})
for p in ['A', 'B']:
    print("\n", p)
    for key in ['W_ih', 'W_hh', 'V']:
        a = np.asarray(W[p+'_'+key])
        print(key, 'singular values', np.round(np.linalg.svd(a, compute_uv=False), 5))
    for key in ['W_ih', 'W_hh', 'b_ih', 'b_hh']:
        a = np.asarray(W[p+'_'+key])
        print(key, 'gate norms', [round(np.linalg.norm(t), 5) for t in np.split(a, 3)])
print("files:", os.listdir('/work'))
