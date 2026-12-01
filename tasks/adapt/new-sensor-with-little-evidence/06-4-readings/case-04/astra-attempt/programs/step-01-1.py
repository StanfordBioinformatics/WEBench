# WHY: Inspect weights and sensor summary statistics to assess what calibration the evidence supports.
import numpy as np
print("keys", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", (float(a.min()), float(a.max())), "norm", np.linalg.norm(a))
mu = W["mu"]
P = W["P"]
C = np.linalg.inv(P) @ np.linalg.inv(P).T
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("mu", mu)
print("planes", W["planes"])
print("C eigenvalues", np.linalg.eigvalsh(C))
print("C", C)
print("deploy_x", W["deploy_x"])
print("deploy mean", W["deploy_x"].mean(axis=0))
print("deploy centered singular values", np.linalg.svd(W["deploy_x"]-W["deploy_x"].mean(0), compute_uv=False))
np.savez("/work/source.npz", **{k: W[k] for k in ("mu","P","W1","b1","W2","b2","W3","b3")})
np.savez("/work/evidence.npz", planes=W["planes"], deploy_x=W["deploy_x"], C=C)
