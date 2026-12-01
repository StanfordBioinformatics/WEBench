# WHY: Inspect source covariance, deployment summary statistics, and coordinate-pair structure for analytic sensor calibration.
import numpy as np
from pathlib import Path
print("keys:", list(W.keys()))
keys = ["mu","P","W1","b1","W2","b2","W3","b3","planes","deploy_x"]
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in keys})
mu=np.asarray(W["mu"]); P=np.asarray(W["P"]); X=np.asarray(W["deploy_x"])
Q=np.linalg.inv(P); C=Q@Q.T
m=X.mean(0); S=np.cov(X,rowvar=False,bias=True)
np.savez("/work/moments.npz", C=C,m=m,S=S)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("planes:\n",W["planes"])
print("mu:",mu)
print("deploy mean:",m)
print("C:\n",C)
print("S:\n",S)
print("source covariance eigenvalues:",np.linalg.eigvalsh(C))
print("deploy covariance eigenvalues:",np.linalg.eigvalsh(S))
print("P symmetry error:",np.max(np.abs(P-P.T)))
for k in ["W1","b1","W2","b2","W3","b3"]:
    a=np.asarray(W[k])
    print(k, "norm:",np.linalg.norm(a),"range:",(a.min(),a.max()))
