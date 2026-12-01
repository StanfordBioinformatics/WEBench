# WHY: Inspect the supplied arrays and sensor moments; no network activations or outputs are computed.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
np.savez('/work/source.npz', **{k: np.asarray(W[k]) for k in W})
mu=np.asarray(W['mu']); P=np.asarray(W['P'])
C=np.linalg.inv(P.T@P)
D=np.asarray(W['deploy_x'])
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("planes", W['planes'])
print("mu",mu)
print("C eig",np.linalg.eigvalsh(C))
print("C std",np.sqrt(np.diag(C)))
print("C corr",C/np.sqrt(np.diag(C)[:,None]*np.diag(C)[None,:]))
print("deploy mean",D.mean(0))
print("deploy centered singular",np.linalg.svd(D-D.mean(0),compute_uv=False))
print("deploy_x",D)
for k in ['W1','b1','W2','b2','W3','b3']:
    a=np.asarray(W[k])
    print(k,a.shape,'range',a.min(),a.max(),'norm',np.linalg.norm(a))
