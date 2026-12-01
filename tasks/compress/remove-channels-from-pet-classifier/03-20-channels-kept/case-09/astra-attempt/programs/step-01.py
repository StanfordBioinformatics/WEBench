# WHY: Inspect weight geometry and batch-normalisation scales without evaluating the network.
import numpy as np
print(type(W), sorted(W.keys()))
for name in ("conv6_w", "conv6_b", "bn6_gamma", "bn6_beta", "bn6_mean", "bn6_var",
             "fc1_w", "fc1_b", "fc2_w"):
    a = np.asarray(W[name], dtype=np.float64)
    print(name, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
s = np.asarray(W["bn6_gamma"], dtype=np.float64) / np.sqrt(np.asarray(W["bn6_var"], dtype=np.float64) + 1e-5)
K = np.asarray(W["conv6_w"], dtype=np.float64).reshape(128, -1) * s[:, None]
b = s * (np.asarray(W["conv6_b"]) - np.asarray(W["bn6_mean"])) + np.asarray(W["bn6_beta"])
F = np.asarray(W["fc1_w"], dtype=np.float64)
np.savez("/work/folded.npz", K=K, b=b, F=F, fb=np.asarray(W["fc1_b"], dtype=np.float64))
print("folded bias", b)
for name, a in (("K", K), ("K_with_bias", np.column_stack((K,b))), ("fc1",F), ("fc2",np.asarray(W["fc2_w"]))):
    sv = np.linalg.svd(a, compute_uv=False)
    print(name, "singular values", sv)
    print(name, "rank20 relative residual", np.sqrt(np.sum(sv[20:]**2)/np.sum(sv**2)))
norms=np.linalg.norm(K, axis=1)
C=K@K.T/np.outer(norms,norms)
np.fill_diagonal(C,-2)
print("nearest cosine quantiles", np.quantile(C.max(axis=1), [0,.1,.25,.5,.75,.9,1]))
print("nearest indices", C.argmax(axis=1))
