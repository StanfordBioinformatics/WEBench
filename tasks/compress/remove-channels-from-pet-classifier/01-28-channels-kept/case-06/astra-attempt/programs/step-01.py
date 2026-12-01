# WHY: Inspect source weights and linear dependencies, without evaluating the network.
import numpy as np
from pathlib import Path

print("Keys:", list(W.keys()))
for name in ["conv6_w", "conv6_b", "bn6_gamma", "bn6_beta", "bn6_mean", "bn6_var", "fc1_w", "fc1_b", "fc2_w"]:
    a = np.asarray(W[name], dtype=np.float64)
    print(name, a.shape, "range", a.min(), a.max(), "norm", np.linalg.norm(a))
scale = np.asarray(W["bn6_gamma"], float) / np.sqrt(np.asarray(W["bn6_var"], float) + 1e-5)
A = np.asarray(W["conv6_w"], float).reshape(128, -1) * scale[:, None]
b = (np.asarray(W["conv6_b"], float)-np.asarray(W["bn6_mean"], float))*scale+np.asarray(W["bn6_beta"], float)
F = np.asarray(W["fc1_w"], float)
for name, a in [("folded filters", A), ("augmented filters", np.c_[A,b]), ("fc1", F), ("fc2", W["fc2_w"])]:
    s = np.linalg.svd(a, compute_uv=False)
    print(name, "singular values", np.round(s, 5))
norm = np.linalg.norm(A, axis=1)
corr = (A@A.T)/(norm[:,None]*norm[None,:])
np.fill_diagonal(corr, 0)
print("Max correlations by filter:", np.round(np.max(corr,axis=1),6))
print("folded biases:", np.round(b,5))
print("filter norms:", np.round(norm,5))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
np.savez("/work/folded.npz", A=A, b=b, F=F, f=np.asarray(W["fc1_b"],float))
