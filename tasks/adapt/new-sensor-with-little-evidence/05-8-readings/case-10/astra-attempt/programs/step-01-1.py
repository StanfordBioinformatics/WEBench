# WHY: Inspect supplied weights, source covariance, and deployment moments; no network is run.
import numpy as np
from pathlib import Path
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()), float(a.max()), "norm", float(np.linalg.norm(a)))
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
C = np.linalg.solve(P, np.linalg.solve(P, np.eye(12)).T)
D = np.asarray(W["deploy_x"])
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("planes", W["planes"])
print("source mean", mu)
print("source covariance eigenvalues", np.linalg.eigvalsh(C))
print("source covariance", C)
print("deployment mean", D.mean(axis=0))
print("deployment covariance eigenvalues", np.linalg.eigvalsh(np.cov(D, rowvar=False, bias=True)))
print("deployment readings", D)
np.savez("/work/source.npz", **{k: W[k] for k in ["mu","P","W1","b1","W2","b2","W3","b3"]})
np.savez("/work/evidence.npz", planes=W["planes"], deploy_x=D, C=C)
