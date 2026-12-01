# WHY: Inspect supplied weight tensors and head-only statistics to identify damage directions.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in W:
    a=np.asarray(W[name])
    print(name, a.shape, "range", float(a.min()), float(a.max()), "mean/std", float(a.mean()), float(a.std()))
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
np.set_printoptions(precision=4,suppress=True,linewidth=170)
print("mislabels\n",W["mislabel_matrix"])
print("fc2 biases", W["fc2_b"])
print("fc2 row means", W["fc2_w"].mean(axis=1))
print("fc2 row stds", W["fc2_w"].std(axis=1))
print("fc2 row gram\n", W["fc2_w"]@W["fc2_w"].T)
print("fc1 row bias stats",np.quantile(W["fc1_b"],[0,.1,.25,.5,.75,.9,1]))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
