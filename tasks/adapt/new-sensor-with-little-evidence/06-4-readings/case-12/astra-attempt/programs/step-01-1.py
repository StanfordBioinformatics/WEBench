# WHY: Inspect supplied weights and sensor summary statistics without evaluating any network.
import numpy as np, os
print("W type", type(W))
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "norm", np.linalg.norm(a))
mu=np.asarray(W["mu"]); P=np.asarray(W["P"]); D=np.asarray(W["deploy_x"])
C=np.linalg.inv(P)@np.linalg.inv(P).T
np.set_printoptions(precision=5,suppress=True, linewidth=170)
print("mu",mu)
print("planes",W["planes"])
print("C eigenvalues",np.linalg.eigvalsh(C))
print("C",C)
print("deploy mean",D.mean(0))
print("deploy centered singular values",np.linalg.svd(D-D.mean(0),compute_uv=False))
print("deploy_x",D)
np.savez("/work/source.npz",**{k:np.asarray(W[k]) for k in ["mu","P","W1","b1","W2","b2","W3","b3"]})
np.savez("/work/evidence.npz",planes=W["planes"],deploy_x=D,C=C)
