# WHY: Construct rank-32 candidates by two-sided weighted SVD, using fixed weight/moment-based metrics.
import numpy as np
from scipy.special import ndtr
from pathlib import Path

s = np.load("/work/source_arrays.npz")
w, b, M, L = (s[k] for k in ("W", "b", "M", "L"))
x = s["X_cal"]
n = len(x)
m = x.mean(axis=0)
xc = x - m
cov = xc.T @ xc / (n - 1)
v = np.diag(cov).copy()
# Small spatial variance smoothing avoids assuming unseen border pixels are identically zero.
grid = np.arange(64).reshape(8, 8)
smooth = np.zeros(64)
for i in range(64):
    r, c = divmod(i, 8)
    nb = [grid[rr, cc] for rr, cc in ((r-1,c),(r+1,c),(r,c-1),(r,c+1))
          if 0 <= rr < 8 and 0 <= cc < 8]
    smooth[i] = np.mean(v[nb])
vreg = 0.95*v + 0.05*smooth + 1e-5
T = 0.5*cov + 0.5*np.diag(vreg)
C = T + np.outer(m, m)

coords = np.array([divmod(i, 8) for i in range(64)])
dist2 = ((coords[:, None] - coords[None, :])**2).sum(axis=2)
spatial = np.exp(-dist2 / (2*0.7**2))
Tsp = 0.5*cov + 0.5*np.sqrt(vreg[:,None]*vreg[None,:])*spatial
Csp = Tsp + np.outer(m, m)

G = M.T @ M + (8*np.exp(-2))*L.T @ L
dg = np.diag(G)

def geometry(var):
    S = w @ var @ w.T
    sd = np.sqrt(np.maximum(np.diag(S), 1e-12))
    corr = np.clip(S / np.outer(sd, sd), -1, 1)
    signcorr = (2/np.pi)*np.arcsin(corr)
    # This is a parameter-derived weighting, not an evaluation of ReLU at an input.
    p = ndtr((w @ m + b) / sd)
    amp = np.sqrt(p*(1-p))
    Kbiased = np.outer(p,p) + np.outer(amp,amp)*signcorr
    Kindep = np.outer(p,p) + np.diag(p*(1-p))
    Kzero = 0.25*(np.ones((128,128)) + signcorr)
    return p, Kzero, Kindep, Kbiased

p, Kzero, Kindep, Kbiased = geometry(T)
psp, _, _, Ksp = geometry(Tsp)

# A decoder-weight metric, derived from the standard-normal latent prior and frozen weights.
D1, D2, e1 = s["D1"], s["D2"], s["e1"]
dcov = D1 @ D1.T
ds = np.sqrt(np.diag(dcov))
dr = np.clip(dcov / np.outer(ds,ds), -1, 1)
dp = ndtr(e1/ds)
da = np.sqrt(dp*(1-dp))
dk = np.outer(dp,dp) + np.outer(da,da)*(2/np.pi)*np.arcsin(dr)
J = D1.T @ ((D2.T@D2)*dk) @ D1
J /= np.trace(J)/8
Gdec = M.T @ (0.5*np.eye(8)+0.5*J) @ M + (8*np.exp(-2))*L.T @ L

designs = [
    ("plain", np.eye(128), np.eye(64)),
    ("input", np.eye(128), C),
    ("salience", np.diag(dg), C),
    ("coherent", 0.25*(G+np.diag(dg)), C),
    ("angle", G*Kzero, C),
    ("biased_independent", G*Kindep, C),
    ("biased_angle", G*Kbiased, C),
    ("spatial", G*Ksp, Csp),
    ("decoder", Gdec*Kbiased, C),
]
paths = []
metrics = {}
for name, A, right in designs:
    # A small fixed ridge stabilizes the coordinate transform.
    A = (A+A.T)/2
    A += np.eye(128)*max(np.trace(A)/128, 1e-12)*1e-3
    ca = np.linalg.cholesky(A)
    cc = np.linalg.cholesky(right)
    P, sv, Qh = np.linalg.svd(ca.T @ w @ cc, full_matrices=False)
    U = np.linalg.solve(ca.T, P[:,:32]*np.sqrt(sv[:32]))
    V = np.linalg.solve(cc.T, (np.sqrt(sv[:32])[:,None]*Qh[:32]).T).T
    U, V = np.asarray(U, dtype=np.float64), np.asarray(V, dtype=np.float64)
    path = f"/work/candidate_{name}.npz"
    np.savez(path, U=U, V=V)
    paths.append(path)
    E = U@V-w
    err = float(np.trace(A @ E @ right @ E.T))
    momenterr = float(np.trace(E @ C @ E.T))
    metrics[name] = (err, momenterr)
    print(name, "metric residual", err, "input-moment residual", momenterr,
          "max factor", max(abs(U).max(),abs(V).max()))
np.save("/work/cal_inputs.npy", x)
np.savez("/work/design_moments.npz", mean=m, cov=cov, C=C, Csp=Csp, p=p, J=J)
Path("/work/candidate_paths.txt").write_text("\n".join(paths))
print("Parameter-derived row-weight quantiles:", np.quantile(p,[0,.1,.25,.5,.75,.9,1]))
print("Decoder metric eigenvalues:", np.linalg.eigvalsh(J))
