# WHY: Inspect only supplied weights, their norms, and head singular structure.
import numpy as np
print("Keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()),float(a.max()),
          "mean/std",float(a.mean()),float(a.std()),"norm",float(np.linalg.norm(a)))
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=np.column_stack((W["fc2_w"],W["fc2_b"]))
for name,M in [("fc1",A),("fc2",B),("fc1_w",W["fc1_w"]),("fc2_w",W["fc2_w"])]:
    s=np.linalg.svd(M,compute_uv=False)
    print(name,"singular values",np.round(s[:40],4))
print("fc2 biases",W["fc2_b"])
print("fc1 biases",W["fc1_b"])
print("fc2 row means",np.mean(W["fc2_w"],axis=1))
print("fc2 row std",np.std(W["fc2_w"],axis=1))
print("mislabels\n",W["mislabel_matrix"])
np.savez("/work/original_head.npz", A=A, B=B)
