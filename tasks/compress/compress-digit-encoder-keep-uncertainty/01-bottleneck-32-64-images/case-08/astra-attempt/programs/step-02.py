# WHY: Construct predetermined rank-32 approximations from weights and input summary
# statistics only. No network is evaluated and no behavioral targets are fitted.
import numpy as np, json
from scipy.linalg import eigh
s = np.load("/work/source_arrays.npz")
A, X = s["W"], s["X_cal"]
m = X.mean(axis=0)
Z = X - m
S = Z.T @ Z / len(X)
G = s["M"].T @ s["M"] + 0.5 * (s["L"].T @ s["L"])
g = np.diag(G)
diagG = np.diag(g)
specs = [
    ("uniform15", None, .15),
    ("diag03", 0., .03), ("diag15", 0., .15),
    ("mix50_03", .5, .03), ("mix50_15", .5, .15), ("mix50_35", .5, .35),
    ("mix80_03", .8, .03), ("mix80_15", .8, .15), ("mix80_35", .8, .35),
]
records = []
for name, rho, shrink in specs:
    H = np.eye(128) if rho is None else ((1-rho)*diagG + rho*G)
    H = H / (np.trace(H)/128)
    vals, vecs = eigh(H)
    Hhalf = (vecs * np.sqrt(vals)) @ vecs.T
    Hinvhalf = (vecs / np.sqrt(vals)) @ vecs.T
    C = np.outer(m,m) + (1-shrink)*S + shrink*np.diag(np.diag(S))
    C += 1e-4 * np.eye(64)
    B = Hhalf @ A
    # Exact preservation of W m, followed by the best 31 residual weight directions.
    q0 = B @ m
    q0 /= np.linalg.norm(q0)
    P = np.eye(128) - np.outer(q0,q0)
    K = P @ (B @ C @ B.T) @ P
    val, vec = eigh((K+K.T)/2)
    Q = np.column_stack([q0, vec[:,-31:]])
    Q, _ = np.linalg.qr(Q)
    U0, V0 = Hinvhalf @ Q, Q.T @ B
    # Rebalance factors without changing their product.
    u, sv, vt = np.linalg.svd(U0 @ V0, full_matrices=False)
    U = u[:,:32] * np.sqrt(sv[:32])
    V = np.sqrt(sv[:32,None]) * vt[:32]
    path = "/work/" + name + ".npz"
    np.savez(path, U=U.astype(np.float64), V=V.astype(np.float64))
    E = A-U@V
    rec = dict(name=name, path=path, rho=rho, shrink=shrink,
               mean_preservation=float(np.linalg.norm(E@m)),
               moment_weight_error=float(np.trace(E@C@E.T)),
               output_metric_error=float(np.trace(H@E@C@E.T)),
               max_factor=float(max(abs(U).max(),abs(V).max())))
    records.append(rec)
    print(rec)
with open("/work/candidate_designs.json","w") as f:
    json.dump(records,f,indent=2)
# Prepare input batches; this is only copying supplied images.
for j in range(4):
    np.save(f"/work/cal{j}.npy", X[16*j:16*(j+1)])
for j in range(8):
    np.save(f"/work/cal8_{j}.npy", X[8*j:8*(j+1)])
