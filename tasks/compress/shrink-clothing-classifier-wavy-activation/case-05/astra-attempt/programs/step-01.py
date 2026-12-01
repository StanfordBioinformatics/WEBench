# WHY: Inspect supplied weight tensors and spectra to guide a weight-only low-rank design.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", a.min(), a.max(),
          "mean/std", a.mean(), a.std(), "norm", np.linalg.norm(a))
np.savez('/work/source_weights.npz', **{k: np.asarray(W[k]) for k in W})
for k in ['W1','W2','W3']:
    a=np.asarray(W[k], dtype=np.float64)
    s=np.linalg.svd(a,compute_uv=False)
    print(k, 'singular values:', np.round(s[:35],5))
    print(k, 'energy ranks 4,8,9,10,16,32:',
          [(r,float(np.sum(s[:r]**2)/np.sum(s**2))) for r in [4,8,9,10,16,32] if r<=len(s)])
print("b2:", np.round(W['b2'],4))
print("b3:", np.round(W['b3'],4))
print("work files", os.listdir('/work'))
