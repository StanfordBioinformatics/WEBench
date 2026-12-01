# WHY: Inspect only supplied weights, including head norms, class geometry, and spectra.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W), list(W.keys()))
for name in W:
    a=np.asarray(W[name])
    print(name, a.shape, "range",float(a.min()),float(a.max()),"mean",float(a.mean()),"std",float(a.std()))
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W})
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("fc2 bias", B[:,-1])
print("fc2 row means",B[:,:-1].mean(1))
print("fc2 row norms",np.linalg.norm(B[:,:-1],axis=1))
print("fc2 Gram",B[:,:-1]@B[:,:-1].T)
print("head singular values fc1",np.linalg.svd(A,compute_uv=False))
print("head singular values fc2",np.linalg.svd(B,compute_uv=False))
print("mislabel matrix",W["mislabel_matrix"])
