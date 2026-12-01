# WHY: Inspect supplied weights and sensor statistics to identify an algebraic calibration strategy.
import numpy as np
print("Arrays:", [(k, np.asarray(v).shape) for k,v in W.items()])
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
C = np.linalg.inv(P @ P)
np.set_printoptions(precision=6, suppress=True, linewidth=160)
print("mu:", mu)
print("planes:", W["planes"])
print("C eigenvalues:", np.linalg.eigvalsh(C))
print("C:", C)
print("deploy_x:", W["deploy_x"])
print("deployment mean:", np.mean(W["deploy_x"], axis=0))
for k in ["P","W1","b1","W2","b2","W3","b3"]:
    v = np.asarray(W[k])
    print(k, "min/max/norm:", v.min(), v.max(), np.linalg.norm(v))
    if v.ndim == 2:
        print("singular values:", np.linalg.svd(v, compute_uv=False))
np.savez("/work/source.npz", **{k:np.asarray(W[k]) for k in ["mu","P","W1","b1","W2","b2","W3","b3"]})
np.savez("/work/evidence.npz", C=C, planes=W["planes"], deploy_x=W["deploy_x"])
