# WHY: Inspect weight statistics and spectra; no inputs or network activations are computed.
import numpy as np
print(type(W))
for k in ["W1","b1","W2","b2","W3","b3","W4","b4","lost_units"]:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "mean/std", (a.mean(),a.std()))
lost=np.asarray(W["lost_units"],int)
keep=np.setdiff1d(np.arange(16),lost)
print("lost",lost,"keep",keep)
for k in ["W1","W2","W3","W4"]:
    a=np.asarray(W[k])
    print(k,"singular values",np.linalg.svd(a,compute_uv=False)[:30])
print("W2 row norms",np.linalg.norm(W["W2"],axis=1))
print("W3 col norms",np.linalg.norm(W["W3"],axis=0))
print("b2",W["b2"])
np.savez("/work/source_weights.npz",**{k:np.asarray(W[k]) for k in W})
