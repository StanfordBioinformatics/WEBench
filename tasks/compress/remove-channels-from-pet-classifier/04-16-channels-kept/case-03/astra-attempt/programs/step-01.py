# WHY: Inspect weight shapes, scales, and singular spectra to identify weight-only compression structure.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ["conv6_w", "conv6_b", "bn6_gamma", "bn6_beta", "bn6_mean", "bn6_var", "fc1_w", "fc1_b", "fc2_w", "fc2_b"]:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "range", float(a.min()), float(a.max()), "norm", float(np.linalg.norm(a)))
s = np.asarray(W["bn6_gamma"], dtype=np.float64) / np.sqrt(np.asarray(W["bn6_var"], dtype=np.float64) + 1e-5)
A = np.asarray(W["conv6_w"], dtype=np.float64).reshape(128,-1) * s[:,None]
b = (np.asarray(W["conv6_b"]) - np.asarray(W["bn6_mean"])) * s + np.asarray(W["bn6_beta"])
B = np.asarray(W["fc1_w"], dtype=np.float64)
np.savez("/work/folded.npz", A=A, b=b, B=B, c=np.asarray(W["fc1_b"], dtype=np.float64), D=np.asarray(W["fc2_w"], dtype=np.float64), e=np.asarray(W["fc2_b"], dtype=np.float64))
for name, a in [("folded6", A), ("folded6_aug", np.column_stack([A,b])), ("fc1", B), ("fc2", W["fc2_w"]), ("fc1_times_folded6", B@A)]:
    sv = np.linalg.svd(a, compute_uv=False)
    print(name, "singular values:", np.round(sv,5))
    print("energy at 8,16,24,32:", [float(np.sum(sv[:k]**2)/np.sum(sv**2)) for k in (8,16,24,32)])
print("folded biases:", np.round(b,5))
print("bn6_gamma:", np.round(W["bn6_gamma"],5))
print("bn6_beta:", np.round(W["bn6_beta"],5))
