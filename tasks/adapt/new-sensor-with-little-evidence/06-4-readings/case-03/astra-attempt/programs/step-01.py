# WHY: Inspect supplied weights and sensor summary statistics to assess what calibration evidence is available.
import numpy as np
from pathlib import Path
print("arrays:", list(W.keys()))
mu=np.array(W["mu"]); P=np.array(W["P"])
C=np.linalg.inv(P.T@P)
vals=np.linalg.eigvalsh(C)
print("mu:",mu)
print("planes:",W["planes"])
print("covariance eigenvalues:",vals)
print("covariance:\n",C)
print("deploy mean:",np.mean(W["deploy_x"],axis=0))
print("deploy centered Gram:\n",(W["deploy_x"]-np.mean(W["deploy_x"],axis=0))@(W["deploy_x"]-np.mean(W["deploy_x"],axis=0)).T)
for k in ["P","W1","b1","W2","b2","W3","b3"]:
    a=np.array(W[k])
    print(k,"shape",a.shape,"range",a.min(),a.max(),"norm",np.linalg.norm(a))
    if a.ndim==2: print("singular values:",np.linalg.svd(a,compute_uv=False))
np.savez("/work/source_arrays.npz",**{k:np.array(v) for k,v in W.items()})
