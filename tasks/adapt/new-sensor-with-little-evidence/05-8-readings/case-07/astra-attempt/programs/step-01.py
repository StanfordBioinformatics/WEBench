# WHY: Inspect supplied weights and permitted data summaries to assess whether moment-based sensor calibration is identifiable.
import numpy as np, os
print("keys", list(W.keys()))
for k,v in W.items():
    a=np.asarray(v)
    print(k,a.shape,a.dtype,"range",float(a.min()),float(a.max()),"norm",float(np.linalg.norm(a)))
mu=np.asarray(W["mu"]); P=np.asarray(W["P"]); X=np.asarray(W["deploy_x"])
C=np.linalg.inv(P) @ np.linalg.inv(P).T
m=X.mean(0)
S=(X-m).T@(X-m)/len(X)
print("planes",W["planes"])
print("mu",mu)
print("deploy mean",m)
print("source covariance eigenvalues",np.linalg.eigvalsh(C))
print("deployment covariance eigenvalues",np.linalg.eigvalsh(S))
print("source covariance\n",C)
print("P eigenvalues",np.linalg.eigvalsh(P))
print("W1 singular values",np.linalg.svd(W["W1"],compute_uv=False))
os.makedirs("/work",exist_ok=True)
np.savez("/work/inputs.npz",**{k:np.asarray(v) for k,v in W.items()})
np.savez("/work/moments.npz",C=C,m=m,S=S)
