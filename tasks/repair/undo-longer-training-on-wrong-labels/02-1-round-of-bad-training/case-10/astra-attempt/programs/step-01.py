# WHY: Inspect supplied weight arrays and head statistics using weights only.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()), float(a.max()), "mean/std", float(a.mean()), float(a.std()))
os.makedirs("/work", exist_ok=True)
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
print("fc1 singular values:", np.linalg.svd(A,compute_uv=False)[:30])
print("fc2 row statistics: j, mean, std, norm, bias, positive fraction")
for j in range(12):
    b=W["fc2_w"][j]
    print(j, np.mean(b), np.std(b), np.linalg.norm(b), W["fc2_b"][j], np.mean(b>0))
print("fc2 row cosine similarities:")
Q=W["fc2_w"]
print(np.round(Q@Q.T/np.outer(np.linalg.norm(Q,axis=1),np.linalg.norm(Q,axis=1)),3))
