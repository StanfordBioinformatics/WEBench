# WHY: Measure weight-only ranks, correlations, and spatial patterns to guide tensor compression.
import numpy as np
W = np.load("/work/source_weights.npz")
def report(A, label):
    A = A.reshape(A.shape[0], -1)
    s = np.linalg.svd(A, compute_uv=False)
    e = np.cumsum(s*s)/np.sum(s*s)
    G = A@A.T
    d = np.sqrt(np.diag(G))
    R = G / np.maximum(d[:,None]*d[None,:], 1e-20)
    np.fill_diagonal(R, -2)
    print(label, "energy ranks", [(i, round(float(e[min(i,len(e))-1]),3)) for i in [4,8,16,32,48,64]],
          "nearest cos mean/range", np.round([R.max(1).mean(),R.max(1).min(),R.max(1).max()],3))
for i in range(1,7):
    A=W[f"conv{i}_w"]
    report(A,f"conv{i} full")
    report(A.sum((2,3)),f"conv{i} DC")
    print("spatial norms",np.round(np.sqrt((A*A).sum((0,1))),3))
    print("bias",np.round(W[f"conv{i}_b"],3))
for k in ["fc1_w","fc2_w"]:
    report(W[k],k)
print("fc1 positive/negative row sums",np.round(np.column_stack([
    np.maximum(W["fc1_w"],0).sum(1),np.minimum(W["fc1_w"],0).sum(1),
    W["fc1_b"]]),2))
print("attention",np.round(W["attn_q"],3))
print("fc2 subset row norms",np.linalg.norm(W["fc2_w"][W["subset"].astype(int)],axis=1))
