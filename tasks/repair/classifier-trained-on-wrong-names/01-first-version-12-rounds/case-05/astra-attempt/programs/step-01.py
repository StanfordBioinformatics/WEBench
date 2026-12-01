# WHY: Inspect supplied weights and head geometry without running the network.
import numpy as np
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "mean", float(a.mean()), "std", float(a.std()),
          "min", float(a.min()), "max", float(a.max()), "norm", float(np.linalg.norm(a)))
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 bias",W["fc2_b"])
print("fc1 bias",W["fc1_b"])
print("fc2 row norms",np.linalg.norm(W["fc2_w"],axis=1))
print("fc2 row means",W["fc2_w"].mean(axis=1))
print("fc2 gram\n",W["fc2_w"]@W["fc2_w"].T)
print("fc1 top singular",np.linalg.svd(A,compute_uv=False)[:30])
print("fc2 singular",np.linalg.svd(B,compute_uv=False))
print("mislabels\n",W["mislabel_matrix"])
