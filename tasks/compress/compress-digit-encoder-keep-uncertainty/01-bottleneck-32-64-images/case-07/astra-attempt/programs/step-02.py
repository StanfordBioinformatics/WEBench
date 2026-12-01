# WHY: Construct rank-32 approximations using only weights and calibration mean/covariance.
# No individual input is propagated through any network.
import numpy as np, json, os
s = np.load("/work/source_arrays.npz")
st = np.load("/work/input_stats.npz")
A, M, L = s["W"], s["M"], s["L"]
mean, cov = st["mean"], st["cov"]
n = A.shape[0]
I = np.eye(n)

def metric(kind, gamma=.25, beta=1.):
    H = M.T@M + gamma*(L.T@L)
    if kind == "identity":
        return I.copy()
    if kind == "diagonal":
        return np.diag(np.diag(H))
    if kind == "head":
        return H + beta*np.diag(np.diag(H))
    if kind == "row_correlation":
        # An analytic PSD Schur metric built solely from weight-row angles.
        norms = np.linalg.norm(A, axis=1)
        corr = (A@A.T)/np.outer(norms,norms)
        corr = np.clip(corr, -1., 1.)
        np.fill_diagonal(corr,1.)
        return H*(1. + 2./np.pi*np.arcsin(corr))
    raise ValueError(kind)

specs = [
    ("c01_cov",        "identity",        .25, 1.,  .15),
    ("c02_diagonal",   "diagonal",        .25, 1.,  .15),
    ("c03_head",       "head",            .25, 1.,  .15),
    ("c04_headstrong", "head",            .25, .25, .15),
    ("c05_headmild",   "head",            .25, 4.,  .15),
    ("c06_unshrunk",   "head",            .25, 1.,  .00),
    ("c07_shrunk",     "head",            .25, 1.,  .40),
    ("c08_strong_reg", "head",            .25, .25, .40),
    ("c09_logvar",     "head",           1.00, 1.,  .15),
    ("c10_logstrong",  "head",           1.00, .25, .15),
    ("c11_rowmetric",  "row_correlation", .25, 1.,  .15),
]
manifest = []
for name, kind, gamma, beta, alpha in specs:
    Q = metric(kind, gamma, beta)
    Q = (Q+Q.T)/2
    ev, Z = np.linalg.eigh(Q)
    ev = np.maximum(ev, 1e-12*np.max(ev))
    Qhalf = (Z*np.sqrt(ev))@Z.T
    Qinvhalf = (Z/np.sqrt(ev))@Z.T
    C = (1-alpha)*cov + alpha*np.diag(np.diag(cov)) + 1e-5*np.eye(64)
    T = Qhalf@A
    u0 = T@mean
    u0 /= np.linalg.norm(u0)
    P0 = I-np.outer(u0,u0)
    H = P0@(T@C@T.T)@P0
    ee, ZZ = np.linalg.eigh((H+H.T)/2)
    B = np.column_stack((u0, ZZ[:, -31:]))
    B, _ = np.linalg.qr(B)
    U = Qinvhalf@B
    V = B.T@T
    # Balance the two factors without altering their product.
    scale = np.sqrt(np.linalg.norm(V,axis=1)/np.linalg.norm(U,axis=0))
    U = np.asarray(U*scale, dtype=np.float64)
    V = np.asarray(V/scale[:,None], dtype=np.float64)
    path = "/work/"+name+".npz"
    np.savez(path, U=U, V=V)
    E = A-U@V
    manifest.append(dict(name=name,path=path,kind=kind,gamma=gamma,beta=beta,alpha=alpha))
    print(name, "mean-product error", np.linalg.norm(E@mean),
          "calibration quadratic weight error", np.trace(E@st["second"]@E.T),
          "factor max", max(np.abs(U).max(),np.abs(V).max()))
with open("/work/candidates.json","w") as f:
    json.dump(manifest,f,indent=2)
for i in range(4):
    np.save(f"/work/cal_{i}.npy", s["X_cal"][16*i:16*(i+1)])
# A valid provisional answer, prior to any behavioral evaluation.
c = np.load("/work/c03_head.npz")
np.savez("/work/answer.npz", U=c["U"], V=c["V"])
print("Built all 11 candidates. Planned evaluation: all 64 calibration images per candidate and source.")
