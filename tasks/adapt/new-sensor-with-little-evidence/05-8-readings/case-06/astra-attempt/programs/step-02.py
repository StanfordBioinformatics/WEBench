# WHY: Compute pairwise covariance-based calibration estimates and weight sensitivities; no network evaluation.
import numpy as np
from scipy.linalg import block_diag
D = np.load("/work/source_arrays.npz")
T = np.load("/work/summaries.npz")
C, S, m = T["C"], T["S"], T["m"]
mu, P, W1 = D["mu"], D["P"], D["W1"]
pairs = D["planes"].astype(int)
np.set_printoptions(precision=5, suppress=True, linewidth=180)
pairangles = []
for b, ij in enumerate(pairs):
    cb = C[np.ix_(ij,ij)]
    sb = S[np.ix_(ij,ij)]*8/7
    ec, uc = np.linalg.eigh(cb)
    es, us = np.linalg.eigh(sb)
    a = np.arctan2(us[1,1],us[0,1])-np.arctan2(uc[1,1],uc[0,1])
    a = (a+np.pi/2)%np.pi-np.pi/2
    pairangles.append(a)
    g = np.sqrt(np.trace(sb)/np.trace(cb))
    R = np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    beta = m[ij]-g*R@mu[ij]
    metric = (W1@P)[:,ij]@uc
    print("pair",b, ij, "source eig",ec,"sample eig",es,
          "theta deg",a*180/np.pi,"gain",g,"beta",beta)
    print("  W1 physical eigenvector sensitivities:", np.linalg.norm(metric,axis=0),
          "standardized:", np.linalg.norm(metric,axis=0)*np.sqrt(ec))
print("W1 column norms:", np.linalg.norm(W1,axis=0))
print("layer Frobenius norms:", [np.linalg.norm(D[k]) for k in ["W1","W2","W3"]])
print("bias norms:", [np.linalg.norm(D[k]) for k in ["b1","b2","b3"]])
print("W3 row norms", np.linalg.norm(D["W3"],axis=1))
print("W3 row correlations\n", np.corrcoef(D["W3"]))
print("W2 singular values",np.linalg.svd(D["W2"],compute_uv=False))
print("W3 singular values",np.linalg.svd(D["W3"],compute_uv=False))
np.save("/work/pairangles.npy",np.array(pairangles))
