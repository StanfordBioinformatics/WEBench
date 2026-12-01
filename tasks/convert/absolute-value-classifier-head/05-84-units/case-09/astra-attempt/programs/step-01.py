# WHY: Inspect supplied weight arrays and weight-only statistics; no network is evaluated.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    x=np.asarray(W[k])
    print(k, x.shape, x.dtype, "range", (float(x.min()),float(x.max())))
os.makedirs('/work',exist_ok=True)
np.savez('/work/source_arrays.npz', **{k:np.asarray(W[k]) for k in W})
T=np.c_[W['src_W'],W['src_b']]
r=np.linalg.norm(T,axis=1)
a=np.linalg.norm(W['src_A'],axis=0)
print("input row norms:", np.round(np.sort(r),5))
print("output column norms:", np.round(np.sort(a),5))
U=T/r[:,None]
D=U@U.T
np.fill_diagonal(D,0)
print("nearest absolute cosine quantiles:",np.quantile(np.max(np.abs(D),axis=1),[0,.1,.25,.5,.75,.9,1]))
print("source output-weight singular values:",np.linalg.svd(W['src_A'],compute_uv=False))
