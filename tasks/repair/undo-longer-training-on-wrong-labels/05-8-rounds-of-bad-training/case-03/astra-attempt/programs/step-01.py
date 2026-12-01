# WHY: Inspect only supplied weight arrays, head statistics, and singular spectra.
import numpy as np
print("keys", list(W.keys()))
np.set_printoptions(precision=5, suppress=True, linewidth=180)
for name in W:
    a=np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "mean/std", (a.mean(),a.std()), "norm",np.linalg.norm(a))
A=np.column_stack([W["fc1_w"], W["fc1_b"]])
B=np.column_stack([W["fc2_w"], W["fc2_b"]])
print("fc1 spectrum",np.linalg.svd(A,compute_uv=False))
print("fc2 spectrum",np.linalg.svd(B,compute_uv=False))
print("fc2 biases",W["fc2_b"])
print("fc2 row means", W["fc2_w"].mean(axis=1))
print("fc2 row norms",np.linalg.norm(W["fc2_w"],axis=1))
print("fc1 bias",W["fc1_b"])
print("fc2 row cosines", W["fc2_w"]@W["fc2_w"].T/np.outer(np.linalg.norm(W["fc2_w"],axis=1),np.linalg.norm(W["fc2_w"],axis=1)))
print("mislabels", W["mislabel_matrix"])
