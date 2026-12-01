# WHY: Inspect weight-only norms, spectra, and class-row geometry to identify likely shared head drift.
import numpy as np
print("keys:", list(W.keys()))
for name in W:
    a=np.asarray(W[name])
    print(name, a.shape, "mean",float(a.mean()),"std",float(a.std()),"norm",float(np.linalg.norm(a)),"minmax",float(a.min()),float(a.max()))
A=np.c_[W["fc1_w"], W["fc1_b"]]
B=np.c_[W["fc2_w"], W["fc2_b"]]
print("fc1 singular values:",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values:",np.linalg.svd(B,compute_uv=False))
print("fc2 biases:",W["fc2_b"])
print("fc1 biases:",W["fc1_b"])
print("fc2 row norms:",np.linalg.norm(W["fc2_w"],axis=1))
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("fc2 row means:",W["fc2_w"].mean(axis=1))
print("fc2 row cosines:\n", W["fc2_w"]@W["fc2_w"].T/np.outer(np.linalg.norm(W["fc2_w"],axis=1),np.linalg.norm(W["fc2_w"],axis=1)))
print("mislabel:\n",W["mislabel_matrix"])
np.savez("/work/weight_copy.npz",**{k:np.asarray(v) for k,v in W.items()})
