# WHY: Inspect supplied arrays and source/deployment summary statistics without running the network.
import numpy as np
from pathlib import Path
print("keys:", list(W.keys()))
mu=np.asarray(W["mu"]); P=np.asarray(W["P"]); X=np.asarray(W["deploy_x"])
Q=np.linalg.inv(P); C=Q@Q.T
m=X.mean(axis=0); S=(X-m).T@(X-m)/len(X)
np.set_printoptions(precision=5,suppress=True,linewidth=150)
print("planes:", W["planes"])
print("mu:",mu)
print("deploy mean:",m)
print("source covariance:\n",C)
print("source covariance eigenvalues:",np.linalg.eigvalsh(C))
print("deploy covariance eigenvalues:",np.linalg.eigvalsh(S))
print("source standard deviations:",np.sqrt(np.diag(C)))
print("deploy standard deviations:",np.sqrt(np.diag(S)))
print("P symmetry error:",np.max(np.abs(P-P.T)))
for k in ["W1","b1","W2","b2","W3","b3"]:
    v=W[k]; print(k, v.shape, "norm",np.linalg.norm(v),"minmax",v.min(),v.max())
np.savez("/work/source.npz", **{k:np.asarray(W[k]) for k in ["mu","P","W1","b1","W2","b2","W3","b3"]})
np.savez("/work/evidence.npz", X=X,C=C,mean=m,cov=S,planes=W["planes"])
