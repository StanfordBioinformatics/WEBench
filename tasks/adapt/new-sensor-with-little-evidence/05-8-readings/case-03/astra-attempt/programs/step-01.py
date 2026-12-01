# WHY: Inspect supplied weights and sensor summary statistics; no network evaluations.
import numpy as np
print("Keys:", list(W.keys()))
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
C = np.linalg.inv(P) @ np.linalg.inv(P).T
D = np.asarray(W["deploy_x"])
m = D.mean(axis=0)
S = (D-m).T@(D-m)/len(D)
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("planes:", W["planes"])
print("mu:", mu)
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("source covariance:\n", C)
print("deployment mean:", m)
print("deployment covariance:\n", S)
print("deployment covariance eigenvalues:", np.linalg.eigvalsh(S))
for k in ("W1","b1","W2","b2","W3","b3"):
    v=np.asarray(W[k])
    print(k, v.shape, "min/max",v.min(),v.max(),"norm",np.linalg.norm(v))
np.savez("/work/source_copy.npz", **{k:np.asarray(W[k]) for k in W.keys()})
np.savez("/work/stats.npz", C=C, m=m, S=S)
