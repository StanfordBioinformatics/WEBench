# WHY: Inspect weight structure and spectra to identify a weight-only compression design.
import numpy as np
print(type(W))
print(list(W.keys()))
C = np.asarray(W["conv6_w"], dtype=np.float64).reshape(128, -1)
s = np.asarray(W["bn6_gamma"], dtype=np.float64) / np.sqrt(np.asarray(W["bn6_var"], dtype=np.float64) + 1e-5)
A = s[:,None] * C
b = s * (np.asarray(W["conv6_b"]) - np.asarray(W["bn6_mean"])) + np.asarray(W["bn6_beta"])
F = np.asarray(W["fc1_w"], dtype=np.float64)
np.savez("/work/source_weights.npz", **{k: np.array(v) for k,v in W.items()})
np.savez("/work/folded.npz", A=A, b=b, F=F, f=np.asarray(W["fc1_b"], dtype=np.float64))
for name, M in [("conv6 raw", C), ("conv6 folded", A), ("conv6 affine", np.c_[A,b]), ("fc1", F), ("fc1@conv6", F@A)]:
    sv = np.linalg.svd(M, compute_uv=False)
    print(name, "norm", np.linalg.norm(M), "singular values", np.round(sv[:40],5))
    print("residual energy after 12", np.sum(sv[12:]**2)/np.sum(sv**2))
for k in ["bn6_gamma", "bn6_beta", "bn6_mean", "bn6_var", "conv6_b", "fc1_b"]:
    v = np.asarray(W[k])
    print(k, "min/median/max", np.min(v), np.median(v), np.max(v))
print("folded bias", np.round(b,4))
print("folded row norms", np.round(np.linalg.norm(A,axis=1),4))
