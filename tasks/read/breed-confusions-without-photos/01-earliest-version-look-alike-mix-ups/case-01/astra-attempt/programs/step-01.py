# WHY: Inspect the supplied tensors and class-head geometry using weights only.
import numpy as np
from collections.abc import Mapping
print("W type:", type(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())), "mean/std", (float(a.mean()),float(a.std())))
A=np.asarray(W["fc2_w"])
print("fc2 biases:", W["fc2_b"])
print("fc2 row norms:", np.linalg.norm(A,axis=1))
print("fc2 cosine:\n", np.round(A@A.T / np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
print("name indices:",np.argmax(W["names_onehot"],axis=1))
np.savez("/work/weight_summary.npz", head_cos=A@A.T / np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)))
