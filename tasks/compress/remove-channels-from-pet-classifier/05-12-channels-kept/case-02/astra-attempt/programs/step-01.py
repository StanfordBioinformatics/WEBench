# WHY: Inspect supplied weights and the spectra of weight matrices; no network inputs or activations are computed.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(a.min()), float(a.max()), "norm", float(np.linalg.norm(a)))
s = W["bn6_gamma"] / np.sqrt(W["bn6_var"] + 1e-5)
K = W["conv6_w"].astype(np.float64).reshape(128, -1) * s[:,None]
b = (W["conv6_b"] - W["bn6_mean"]) * s + W["bn6_beta"]
F = W["fc1_w"].astype(np.float64)
for name, a in [("folded conv6", K), ("augmented conv6", np.c_[K,b]), ("fc1", F), ("fc1@conv6", F@K)]:
    sv = np.linalg.svd(a, compute_uv=False)
    print(name, "singular values:", sv)
    print("rank-12 squared energy", np.sum(sv[:12]**2)/np.sum(sv**2))
np.savez("/work/folded.npz", K=K, b=b, F=F, fb=W["fc1_b"], O=W["fc2_w"], ob=W["fc2_b"])
