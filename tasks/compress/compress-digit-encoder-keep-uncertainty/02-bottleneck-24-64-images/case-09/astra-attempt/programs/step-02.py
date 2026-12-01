# WHY: Construct rank-24 approximations using only weights and calibration mean/covariance.
import numpy as np, json
from pathlib import Path
s = np.load("/work/source_arrays.npz")
t = np.load("/work/input_summaries.npz")
A, M, L = s["W"], s["M"], s["L"]
C, mean = t["covariance"], t["mean"]
n = len(s["X_cal"])
var = np.diag(C)
# Diagonal shrinkage guards against covariance estimation error from 64 images.
target = np.diag(np.maximum(var, 1e-4))
G = M.T @ M + L.T @ L
GM = M.T @ M
GL = M.T @ M + 4*(L.T @ L)
# A decoder weight-space metric, with diagonal protection for its ReLU.
H = s["D2"].T @ s["D2"]
Q = s["D1"].T @ (H + np.diag(np.diag(H))) @ s["D1"]
Q *= 8/np.trace(Q)
GD = M.T @ ((np.eye(8)+Q)/2) @ M + L.T @ L
designs = [
    ("c01_cov", .15, np.eye(128)),
    ("c02_diagonal", .15, np.diag(np.diag(G))),
    ("c03_balanced_lowshrink", .05, G + np.diag(np.diag(G))),
    ("c04_balanced", .15, G + np.diag(np.diag(G))),
    ("c05_balanced_highshrink", .35, G + np.diag(np.diag(G))),
    ("c06_coupled", .15, G + .25*np.diag(np.diag(G))),
    ("c07_protected", .15, G + 3*np.diag(np.diag(G))),
    ("c08_protected_highshrink", .35, G + 3*np.diag(np.diag(G))),
    ("c09_coupled_highshrink", .35, G + .25*np.diag(np.diag(G))),
    ("c10_meanmetric", .15, GM + np.diag(np.diag(GM))),
    ("c11_decodermetric", .15, GD + np.diag(np.diag(GD))),
    ("c12_logvarmetric", .15, GL + np.diag(np.diag(GL))),
]
def root_pair(B):
    val, vec = np.linalg.eigh((B+B.T)/2)
    val = np.maximum(val, max(val.max()*1e-12, 1e-12))
    return (vec*np.sqrt(val)) @ vec.T, (vec/np.sqrt(val)) @ vec.T
manifest = []
for name, shrink, metric in designs:
    S = (1-shrink)*C + shrink*target + np.outer(mean,mean)
    R, Ri = root_pair(S)
    T, Ti = root_pair(metric)
    P, sig, Z = np.linalg.svd(T @ A @ R, full_matrices=False)
    U = (Ti @ P[:,:24])*np.sqrt(sig[:24])
    V = np.sqrt(sig[:24,None])*(Z[:24] @ Ri)
    path = f"/work/{name}.npz"
    np.savez(path, U=U.astype(np.float64), V=V.astype(np.float64))
    residual = (A-U@V) @ R
    print(name, "weighted discarded fraction", np.sum(sig[24:]**2)/np.sum(sig**2),
          "input-weighted residual", np.linalg.norm(residual)**2,
          "max entry",max(abs(U).max(),abs(V).max()))
    manifest.append(dict(name=name,path=path,shrink=shrink))
Path("/work/candidates.json").write_text(json.dumps(manifest,indent=2))
# Files for EXECUTE; no network arithmetic on these rows.
for j in range(4):
    np.save(f"/work/cal{j}.npy", s["X_cal"][16*j:16*(j+1)])
print("Built",len(manifest),"fixed candidates and four calibration batches.")
