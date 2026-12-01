# WHY: Inspect supplied weights and sensor summary statistics to identify usable geometric structure.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
C = np.linalg.inv(P) @ np.linalg.inv(P).T
X = np.asarray(W["deploy_x"])
np.savez("/work/source.npz", **{k: np.asarray(W[k]) for k in ["mu","P","W1","b1","W2","b2","W3","b3"]})
np.savez("/work/evidence.npz", planes=W["planes"], deploy_x=X, C=C)
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("planes", W["planes"])
print("mu", mu)
print("C eigenvalues", np.linalg.eigvalsh(C))
print("C", C)
print("deployment mean", X.mean(0))
print("deployment centered singular values", np.linalg.svd(X-X.mean(0), compute_uv=False))
print("P symmetric error", np.linalg.norm(P-P.T))
for k in ["W1","W2","W3"]:
    print(k, "sv", np.linalg.svd(W[k],compute_uv=False))
