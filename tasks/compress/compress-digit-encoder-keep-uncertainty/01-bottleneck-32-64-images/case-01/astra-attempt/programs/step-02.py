# WHY: Analyze low-rank residuals using weights and input moments only; no network is evaluated.
import numpy as np
s = np.load("/work/source_arrays.npz")
t = np.load("/work/input_summaries.npz")
A, M, L = s["W"], s["M"], s["L"]
mean, cov = t["mean"], t["cov"]

# Fixed shrinkage stabilizes the covariance estimated from only 64 images.
C = np.outer(mean, mean) + 0.8 * cov + 0.2 * np.diag(np.diag(cov))
C += 1e-4 * np.eye(64)
ev, Q = np.linalg.eigh(C)
Cs = (Q * np.sqrt(ev)) @ Q.T
Ci = (Q * (1 / np.sqrt(ev))) @ Q.T

# A balanced weight-only sensitivity metric for the mean and log-variance heads.
G = M.T @ M + L.T @ L
diag = np.diag(G)
metrics = {
    "input_only": np.eye(128),
    "head_diagonal": np.diag(diag),
    "head_balanced": G + np.diag(diag),
}
for name, H in metrics.items():
    he, HQ = np.linalg.eigh(H)
    Hs = (HQ * np.sqrt(he)) @ HQ.T
    Hi = (HQ * (1 / np.sqrt(he))) @ HQ.T
    P, sv, Qt = np.linalg.svd(Hs @ A @ Cs, full_matrices=False)
    U = (Hi @ P[:, :32]) * np.sqrt(sv[:32])
    V = np.sqrt(sv[:32])[:, None] * (Qt[:32] @ Ci)
    E = A - U @ V
    print(name)
    print("  weighted singular values:", sv)
    print("  unweighted input-moment residual:", np.trace(E @ C @ E.T))
    print("  diagonal-head residual:", np.trace(np.diag(diag) @ E @ C @ E.T))
    print("  balanced-head residual:", np.trace((G + np.diag(diag)) @ E @ C @ E.T))
    print("  moment-mean residual norm:", np.linalg.norm(E @ mean))
    print("  factor max magnitude:", max(np.max(np.abs(U)), np.max(np.abs(V))))
    np.savez("/work/" + name + ".npz", U=U, V=V)

print("Head diagonal weights: min, median, max",
      np.min(diag), np.median(diag), np.max(diag))
