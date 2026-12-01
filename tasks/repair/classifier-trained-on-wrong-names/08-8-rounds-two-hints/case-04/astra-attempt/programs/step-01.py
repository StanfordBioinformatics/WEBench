# WHY: Inspect supplied head weights and mislabel groups using weight statistics only.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("keys:", list(W.keys()))
for name in ["fc1_w","fc1_b","fc2_w","fc2_b","mislabel_matrix"]:
    a = np.asarray(W[name], dtype=np.float64)
    print(name, a.shape, "range", (a.min(),a.max()), "mean",a.mean(),"std",a.std(),"norm",np.linalg.norm(a))
A=np.asarray(W["fc1_w"],dtype=np.float64)
B=np.asarray(W["fc2_w"],dtype=np.float64)
print("fc1 row mean quantiles", np.quantile(A.mean(1),[0,.05,.25,.5,.75,.95,1]))
print("fc1 bias quantiles", np.quantile(W["fc1_b"],[0,.05,.25,.5,.75,.95,1]))
print("fc2 row means",B.mean(1))
print("fc2 row centered norms",np.linalg.norm(B-B.mean(1,keepdims=True),axis=1))
print("fc2 biases",W["fc2_b"])
print("mislabels\n",W["mislabel_matrix"])
print("fc1 singular values", np.linalg.svd(A,compute_uv=False)[:30])
print("fc1 centered singular values", np.linalg.svd(A-A.mean(1,keepdims=True),compute_uv=False)[:30])
print("fc2 row Gram\n", B@B.T)
