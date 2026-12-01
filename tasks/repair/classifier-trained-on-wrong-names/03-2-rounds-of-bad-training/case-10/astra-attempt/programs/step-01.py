# WHY: Inspect supplied weight statistics and head singular values without running the network.
import numpy as np
print("keys:", list(W.keys()))
for name in W:
    a=np.asarray(W[name])
    print(name, a.shape, "mean",float(a.mean()),"std",float(a.std()),"min",float(a.min()),"max",float(a.max()))
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
for name,a in [("fc1",A),("fc2",B)]:
    s=np.linalg.svd(a,compute_uv=False)
    print(name,"singular values",np.round(s,5))
print("fc2 biases",W["fc2_b"])
print("fc2 row means",np.mean(W["fc2_w"],axis=1))
print("fc2 row norms",np.linalg.norm(W["fc2_w"],axis=1))
print("mislabel_matrix",W["mislabel_matrix"])
print("fc2 Gram",np.round(B@B.T,3))
np.savez("/work/original_head.npz",A=A,B=B)
