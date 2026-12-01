# WHY: Inspect supplied weights and sensor summary statistics; no network is evaluated.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", a.min(), a.max(), "norm", np.linalg.norm(a))
np.savez("/work/source.npz", **{k: np.asarray(W[k]) for k in W})
mu = W["mu"]
P = W["P"]
C = np.linalg.inv(P) @ np.linalg.inv(P).T
X = W["deploy_x"]
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("planes", W["planes"])
print("mu", mu)
print("C eigenvalues", np.linalg.eigvalsh(C))
print("C", C)
print("deploy_x", X)
print("deployment mean", X.mean(0))
print("deployment centered covariance", np.cov(X, rowvar=False, bias=True))
print("weight singular values")
for k in ["W1", "W2", "W3"]:
    print(k, np.linalg.svd(W[k], compute_uv=False))
