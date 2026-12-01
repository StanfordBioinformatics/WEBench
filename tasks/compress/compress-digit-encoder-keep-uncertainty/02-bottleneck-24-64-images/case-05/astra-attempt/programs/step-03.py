# WHY: Construct analytic rank-24 candidates from weights and permitted input summary statistics.
import numpy as np
import json
from pathlib import Path

A = np.asarray(W["W"])
M, L = np.asarray(W["M"]), np.asarray(W["L"])
st = np.load("/work/input_stats.npz")
mu, cov, second = st["mean"], st["covariance"], st["second"]
I = np.eye(128)
ridge = 0.001

def roots(Q):
    val, vec = np.linalg.eigh((Q + Q.T)/2)
    val = np.maximum(val, 1e-12)
    return (vec*np.sqrt(val))@vec.T, (vec/np.sqrt(val))@vec.T

H = M.T@M + L.T@L
dh = np.diag(H)
Gdiag = np.diag(dh)
Gbalanced = H + Gdiag
Gcoherent = 4*H + Gdiag
Hlog = M.T@M + 4*(L.T@L)
Glog = Hlog + np.diag(np.diag(Hlog))
# A positive-semidefinite, weight-direction correlation metric.
row_norm = np.linalg.norm(A, axis=1)
corr = (A@A.T) / np.outer(row_norm, row_norm)
gate_gram = 0.25 + np.arcsin(np.clip(corr, -1, 1))/(2*np.pi)
Gcorrelated = H*gate_gram + 0.03*Gdiag

specs = [
    ("cov15", I, .15, False),
    ("cov35", I, .35, False),
    ("head_diagonal", Gdiag, .15, False),
    ("balanced15", Gbalanced, .15, False),
    ("balanced35", Gbalanced, .35, False),
    ("coherent", Gcoherent, .15, False),
    ("mean_preserving", Gbalanced, .15, True),
    ("correlated", Gcorrelated, .15, False),
    ("logvar_weighted", Glog, .15, False),
    ("balanced05", Gbalanced, .05, False),
]
records = []
for name, G, shrink, preserve_mean in specs:
    C = np.outer(mu, mu) + (1-shrink)*cov + shrink*np.diag(np.diag(cov)) + ridge*np.eye(64)
    Cs, Ci = roots(C)
    Gs, Gi = roots(G)
    T = Gs@A@Cs
    if preserve_mean:
        t = Ci@mu
        t /= np.linalg.norm(t)
        p = T@t
        P, s, Q = np.linalg.svd(T - np.outer(p, t), full_matrices=False)
        left = np.column_stack([p, P[:, :23]*s[:23]])
        right = np.vstack([t, Q[:23]])
        B = Gi@left@right@Ci
    else:
        P, s, Q = np.linalg.svd(T, full_matrices=False)
        B = (Gi@P[:, :24]*s[:24])@Q[:24]@Ci
    # Balanced factor gauge; this does not change the rank-24 matrix.
    P, s, Q = np.linalg.svd(B, full_matrices=False)
    U = (P[:, :24]*np.sqrt(s[:24])).astype(np.float64)
    V = (np.sqrt(s[:24])[:, None]*Q[:24]).astype(np.float64)
    path = f"/work/{name}.npz"
    np.savez(path, U=U, V=V)
    E = A-U@V
    rowerr = E@second@E.T
    metrics = {
        "hidden_quadratic": float(np.trace(rowerr)),
        "balanced_quadratic": float(np.sum(Gbalanced*rowerr)),
        "weight_error": float(np.linalg.norm(E)),
        "mean_direction_error": float(np.linalg.norm(E@mu)),
    }
    print(name, metrics)
    records.append({"name":name, "path":path, "shrinkage":shrink,
                    "preserve_mean":preserve_mean, "weight_metrics":metrics})
Path("/work/candidates.json").write_text(json.dumps(records, indent=2))
X = np.asarray(W["X_cal"])
for j in range(4):
    np.save(f"/work/cal{j}.npy", X[16*j:16*(j+1)])
print("Built", len(records), "fixed candidates.")
