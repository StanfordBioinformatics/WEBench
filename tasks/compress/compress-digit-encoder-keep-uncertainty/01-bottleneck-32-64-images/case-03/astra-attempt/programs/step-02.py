# WHY: Build a predetermined family of rank-32 factorizations using only weights
# and calibration mean/covariance. No activations or network outputs are computed.
import numpy as np
import json
from pathlib import Path

A = W["W"]
stats = np.load("/work/statistics.npz")
mu, cov = stats["mean"], stats["covariance"]
second = stats["second"]
I64 = np.eye(64)
def input_metric(shrink):
    return (np.outer(mu, mu) + (1-shrink)*cov
            + shrink*np.diag(np.diag(cov)) + 1e-4*I64)
def row_metric(kind, lweight=1.0):
    H = W["M"].T @ W["M"] + lweight*(W["L"].T @ W["L"])
    diag = np.diag(H)
    base = np.diag(diag + 0.01*diag.mean())
    if kind == "identity":
        return np.eye(128)
    return base + float(kind)*H
def powers(H):
    e, Q = np.linalg.eigh(H)
    assert e.min() > 0
    return (Q*np.sqrt(e))@Q.T, (Q/np.sqrt(e))@Q.T

specs = [
    ("c00_plain", None, "identity", 1),
    ("c01_raw", 0.00, "identity", 1),
    ("c02_sh15", 0.15, "identity", 1),
    ("c03_diag15", 0.15, 0, 1),
    ("c04_cross15", 0.15, 1, 1),
    ("c05_cross3_15", 0.15, 3, 1),
    ("c06_diag35", 0.35, 0, 1),
    ("c07_cross35", 0.35, 1, 1),
    ("c08_cross3_35", 0.35, 3, 1),
    ("c09_crossraw", 0.00, 1, 1),
    ("c10_cross05", 0.05, 1, 1),
    ("c11_logvar15", 0.15, 1, 16),
]
manifest = []
for name, shrink, kind, lw in specs:
    C = I64 if shrink is None else input_metric(shrink)
    G = row_metric(kind, lw)
    Cs, Ci = powers(C)
    Gs, Gi = powers(G)
    P, s, Qt = np.linalg.svd(Gs @ A @ Cs, full_matrices=False)
    U = (Gi @ P[:, :32])*np.sqrt(s[:32])
    V = np.sqrt(s[:32])[:, None]*(Qt[:32] @ Ci)
    path = f"/work/{name}.npz"
    np.savez(path, U=U.astype(np.float64), V=V.astype(np.float64))
    E = U@V-A
    rms = float(np.sqrt(np.trace(E @ second @ E.T)))
    weighted = float(np.sum((Gs@E@Cs)**2))
    manifest.append(dict(name=name, path=path, shrink=shrink, kind=kind,
                         logvar_weight=lw, moment_error=rms, objective=weighted))
    print(name, "moment-weighted matrix error", rms,
          "factor maximum", max(abs(U).max(), abs(V).max()))
Path("/work/candidates.json").write_text(json.dumps(manifest, indent=2))
X = W["X_cal"]
for j in range(4):
    np.save(f"/work/cal{j}.npy", X[j*16:(j+1)*16])
print("Saved 12 fixed candidates and four 16-image input files.")
