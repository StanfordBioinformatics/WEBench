# WHY: Inspect only weight tensors, damage locations, and matrix spectra.
import numpy as np
print(type(W))
for name in ["W1","b1","W2","b2","W3","b3","W4","b4","lost_units"]:
    a=np.asarray(W[name])
    print(name, a.shape, "min/max",a.min(),a.max(),"mean/std",a.mean(),a.std(),"norm",np.linalg.norm(a))
print("lost",W["lost_units"])
for name in ["W1","W2","W3","W4"]:
    a=np.asarray(W[name])
    print(name,"singular values",np.round(np.linalg.svd(a,compute_uv=False)[:40],5))
print("b2",W["b2"])
print("W2 row norms",np.linalg.norm(W["W2"],axis=1))
print("W3 column norms",np.linalg.norm(W["W3"],axis=0))
