# WHY: Inspect weight-derived covariance and deployment mean/covariance for sensor calibration.
import numpy as np
print("keys:", list(W.keys()))
mu = np.array(W["mu"])
P = np.array(W["P"])
C = np.linalg.inv(P) @ np.linalg.inv(P).T
X = np.array(W["deploy_x"])
m = X.mean(axis=0)
S = (X-m).T @ (X-m) / len(X)
print("planes:", W["planes"])
print("source mean:", mu)
print("deploy mean:", m)
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("deploy covariance eigenvalues:", np.linalg.eigvalsh(S))
print("source covariance:\n", C)
print("deploy covariance:\n", S)
for k in ["W1","b1","W2","b2","W3","b3"]:
    a = np.array(W[k])
    print(k, "norm:", np.linalg.norm(a), "range:", (a.min(), a.max()))
np.savez("/work/calibration_stats.npz", C=C, m=m, S=S, n=np.array(len(X)), mu=mu, planes=W["planes"])
