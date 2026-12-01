# WHY: Inspect supplied weights, source covariance, and deployment summary statistics; no network evaluation.
import numpy as np
print("keys", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", a.min(), a.max(), "norm", np.linalg.norm(a))
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
C = np.linalg.inv(P) @ np.linalg.inv(P).T
D = np.asarray(W["deploy_x"])
print("planes", W["planes"])
print("mu", mu)
print("C eigenvalues", np.linalg.eigvalsh(C))
print("C diagonal", np.diag(C))
print("C", C)
print("deploy mean", D.mean(axis=0))
print("deploy centered covariance", np.cov(D, rowvar=False, bias=True))
np.savez("/work/source.npz", **{k: np.array(W[k]) for k in W})
np.save("/work/source_cov.npy", C)
