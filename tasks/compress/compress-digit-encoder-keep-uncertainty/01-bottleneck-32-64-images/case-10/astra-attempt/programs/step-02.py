# WHY: Construct three rank-32 candidates from weights and input moments only.
# The common covariance uses analytic diagonal shrinkage; the three left metrics
# represent hidden-layer error, coordinatewise sensitivity, and masked path sensitivity.
import numpy as np
from pathlib import Path

S = np.load("/work/source_arrays.npz")
Q = np.load("/work/input_moments.npz")
A, M, L = S["W"], S["M"], S["L"]
m, cov = Q["mean"], Q["covariance"]
n = len(S["X_cal"])
cov = cov * n / (n-1)
dg = np.diag(cov)
off2 = np.sum(cov**2) - np.sum(dg**2)
alpha = np.clip(((np.trace(cov)**2 + np.sum(cov**2) - 2*np.sum(dg**2))
                 / ((n-1)*off2)), 0., 1.)
C = (1-alpha)*cov + alpha*np.diag(dg) + np.outer(m,m)
C += np.eye(64)/(12*16**2)
ev, B = np.linalg.eigh(C)
Cr = (B*np.sqrt(np.maximum(ev,0))) @ B.T

# Averaging exp(-logvar) uniformly over its specified range gives this
# weight-only mean-precision scale. 8 is half the squared maximum slope of l.
precision = (np.exp(6)-np.exp(-2))/8
H = precision*(M.T@M) + 8*(L.T@L)
metrics = {
    "moment": np.eye(128),
    "diagonal": np.diag(np.diag(H)),
    "masked": H + np.diag(np.diag(H)),
}
# The masked metric is four times E[P H P] for independent 1/2-valued gates.
# This is a fixed weight-space surrogate, not a calculation of actual gates.
np.savez("/work/design_matrices.npz", C=C, H=H, alpha=alpha, mean=m)
print("diagonal covariance shrinkage", alpha, "precision scale", precision)
print("pixel means\n", m.reshape(8,8))
print("pixel standard deviations\n", np.sqrt(dg).reshape(8,8))

for name, G in metrics.items():
    G = G/(np.trace(G)/128)
    ge, gb = np.linalg.eigh(G)
    Gr = (gb*np.sqrt(ge)) @ gb.T
    Gi = (gb*(1/np.sqrt(ge))) @ gb.T
    F = Gr @ A @ Cr
    # Force the chosen left subspace to contain Gr @ W @ mean.
    q = Gr @ (A @ m)
    q = q / np.linalg.norm(q)
    Fperp = F - np.outer(q, q@F)
    P, s, _ = np.linalg.svd(Fperp, full_matrices=False)
    T, _ = np.linalg.qr(np.column_stack([q, P[:,:31]]))
    Ap = Gi @ T @ (T.T @ Gr @ A)
    # Balanced, well-scaled factors of the constructed rank-32 matrix.
    u, z, vt = np.linalg.svd(Ap, full_matrices=False)
    U = u[:,:32]*np.sqrt(z[:32])
    V = np.sqrt(z[:32,None])*vt[:32]
    np.savez(f"/work/{name}.npz", U=U.astype(np.float64), V=V.astype(np.float64))
    E = U@V-A
    print(name, "mean preservation error", np.linalg.norm(E@m),
          "moment error", np.linalg.norm(E@Cr)**2,
          "own metric error", np.linalg.norm(Gr@E@Cr)**2,
          "max factor", max(np.max(np.abs(U)),np.max(np.abs(V))))
for k in range(16):
    np.save(f"/work/cal4_{k:02d}.npy", S["X_cal"][4*k:4*k+4])
print("Candidates and 16 four-image input batches saved.")
