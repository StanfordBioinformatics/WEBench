# WHY: Inspect supplied weight statistics and head geometry without running the network.
import numpy as np
from pathlib import Path
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("Keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape, "mean/std", a.mean(), a.std(), "norm",np.linalg.norm(a))
A=np.column_stack([W["fc1_w"], W["fc1_b"]])
B=np.column_stack([W["fc2_w"], W["fc2_b"]])
np.savez("/work/weights.npz", **{k:np.asarray(W[k]) for k in W})
print("mislabel",W["mislabel_matrix"])
print("fc2 biases", W["fc2_b"])
print("fc2 row means",W["fc2_w"].mean(axis=1))
print("fc2 row norms",np.linalg.norm(W["fc2_w"],axis=1))
print("fc2 gram\n",W["fc2_w"]@W["fc2_w"].T)
print("fc1 biases",W["fc1_b"])
print("fc1 sv",np.linalg.svd(A,compute_uv=False)[:30])
print("fc2 sv",np.linalg.svd(B,compute_uv=False))
