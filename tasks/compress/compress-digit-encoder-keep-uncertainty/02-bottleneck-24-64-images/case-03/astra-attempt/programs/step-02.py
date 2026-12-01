# WHY: Construct rank-24 candidates using weight-only matrix metrics and input covariance.
import numpy as np, json
from pathlib import Path
S = np.load("/work/source_arrays.npz")
T = np.load("/work/input_stats.npz")
A, M, L = S["W"], S["M"], S["L"]
C0, m = T["cov"], T["mean"]
n, p = A.shape
P = M.T @ M + L.T @ L
floor = 1e-4
configs = [
    ("c00", .20, "identity", 0., 1.),
    ("c01", .20, "mixed", 1., 1.),
    ("c02", .20, "mixed", 4., 1.),
    ("c03", .20, "mixed", 16., 1.),
    ("c04", .05, "mixed", 4., 1.),
    ("c05", .40, "mixed", 4., 1.),
    ("c06", .20, "schur", 4., 1.),
    ("c07", .40, "schur", 4., 1.),
    ("c08", .20, "mixed", 4., .25),
]
def roots(B):
    ev, Z = np.linalg.eigh((B+B.T)/2)
    assert ev.min() > 0
    return (Z*np.sqrt(ev))@Z.T, (Z/np.sqrt(ev))@Z.T

manifest = []
for name, shrink, metric, alpha, beta in configs:
    C = (1-shrink)*C0 + shrink*np.diag(np.diag(C0)) + floor*np.eye(p)
    C += np.outer(m,m)
    G = M.T @ M + beta*(L.T @ L)
    if metric == "identity":
        Q = np.eye(n)
    elif metric == "mixed":
        Q = np.diag(np.diag(G)) + alpha*G
    else:
        # A PSD Schur-product metric constructed from weight-row cosine similarities.
        H = A @ ((1-shrink)*C0 + shrink*np.diag(np.diag(C0))
                 + floor*np.eye(p)) @ A.T
        scales = np.sqrt(np.diag(H))
        R = H / np.outer(scales, scales)
        Q = np.diag(np.diag(G)) + alpha*(G + G*R)
    Q += 1e-6*np.trace(Q)/n*np.eye(n)
    Cs, Ci = roots(C)
    Qs, Qi = roots(Q)
    u, s, vt = np.linalg.svd(Qs @ A @ Cs, full_matrices=False)
    U0 = Qi @ (u[:,:24]*s[:24])
    V0 = vt[:24] @ Ci
    # Rebalance the factors without changing their product.
    ul, sl, vl = np.linalg.svd(U0 @ V0, full_matrices=False)
    U = ul[:,:24]*np.sqrt(sl[:24])
    V = np.sqrt(sl[:24])[:,None]*vl[:24]
    np.savez(f"/work/{name}.npz", U=U.astype(np.float64), V=V.astype(np.float64))
    E = U@V-A
    rec = dict(name=name, shrink=shrink, metric=metric, alpha=alpha, beta=beta,
               weighted_tail=float(np.sum(s[24:]**2)/np.sum(s**2)),
               covariance_residual=float(np.trace(E@(C0+np.outer(m,m))@E.T)),
               mean_map_residual=float(np.linalg.norm(E@m)),
               weight_residual=float(np.linalg.norm(E)))
    manifest.append(rec)
    print(rec)
Path("/work/manifest.json").write_text(json.dumps(manifest, indent=2))

# Export calibration inputs and fixed mild translations for EXECUTE only.
X = S["X_cal"]
aug = []
directions = [(0,1),(0,-1),(1,0),(-1,0)]
for i in range(16):
    img = X[i].reshape(8,8)
    dy, dx = directions[i % 4]
    shifted = np.zeros((8,8))
    ys = slice(max(0,dy), min(8,8+dy))
    xs = slice(max(0,dx), min(8,8+dx))
    shifted[ys,xs] = img[slice(max(0,-dy),min(8,8-dy)),
                         slice(max(0,-dx),min(8,8-dx))]
    aug.append((np.rint(16*(.75*img+.25*shifted))/16).ravel())
inputs = np.vstack([X, np.asarray(aug)])
np.save("/work/eval_inputs.npy", inputs)
for j in range(5):
    np.save(f"/work/input_batch{j}.npy", inputs[16*j:16*(j+1)])
print("Saved nine fixed candidates and five 16-image input batches.")
