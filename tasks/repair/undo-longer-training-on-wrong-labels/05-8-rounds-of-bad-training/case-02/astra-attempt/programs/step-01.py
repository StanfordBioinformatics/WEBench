# WHY: Inspect supplied weight statistics and class geometry without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "mean/std", float(a.mean()), float(a.std()),
          "range", float(a.min()), float(a.max()))
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
np.savez("/work/head_original.npz", A=A, B=B)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 biases",B[:,-1])
print("fc2 row means", B[:,:-1].mean(1))
print("fc2 row norms", np.linalg.norm(B[:,:-1],axis=1))
print("fc2 centered row cosine")
C=B[:,:-1]-B[:,:-1].mean(0)
C=C/np.linalg.norm(C,axis=1,keepdims=True)
print(C@C.T)
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("mislabel",W["mislabel_matrix"])
