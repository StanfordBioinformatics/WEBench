# WHY: Construct fixed rank-32 candidates from weights and input summary statistics only.
import numpy as np
from pathlib import Path

Z = np.load("/work/source_arrays.npz")
S = np.load("/work/input_statistics.npz")
A, M, L = Z["W"], Z["M"], Z["L"]
C, Cc, m = S["second_moment"], S["covariance"], S["mean"]
n, p, rank = len(Z["X_cal"]), 64, 32

# Stabilize unobserved pixel directions, without assigning them substantial mass.
ridge = 1e-4 * np.trace(Cc) / p
C_emp = C + ridge * np.eye(p)

# A fixed effective-dimension shrinkage rule, using covariance only.
effdim = np.trace(Cc)**2 / np.sum(Cc * Cc)
alpha = effdim / (n + effdim)
C_reg = np.outer(m, m) + (1-alpha)*Cc + alpha*np.diag(np.diag(Cc))
C_reg += ridge*np.eye(p)

# Covariance under a fixed mixture of small spatial translations.
# Each T is an image-independent linear operator, not a network execution.
translations = []
for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
    P = np.zeros((64, 64))
    for y in range(8):
        for x in range(8):
            sy, sx = y-dy, x-dx
            if 0 <= sy < 8 and 0 <= sx < 8:
                P[y*8+x, sy*8+sx] = 1.0
    translations.append(.5*np.eye(64) + .5*P)
C_aug = .6*C_reg + .1*sum(T @ C_reg @ T.T for T in translations)

# Local latent KL scaling at the specification's log-variance offset -2.
# tanh is bounded in slope by 1; l therefore has slope at most 4.
B = np.vstack([M, np.sqrt(8*np.exp(-2))*L])
F = B.T @ B
row_metric = np.diag(np.diag(F))
# For independent balanced binary ReLU slopes, E[G F G] = (F+diag(F))/4.
# The common scalar does not change the minimizer.
H = F + row_metric

def root(C):
    lam, Q = np.linalg.eigh((C+C.T)/2)
    if lam.min() <= 0:
        raise ValueError(lam.min())
    return (Q*np.sqrt(lam))@Q.T, (Q*(1/np.sqrt(lam)))@Q.T

def save_factor(name, U, V):
    # Rebalance the factors by an exact small SVD, without changing their product.
    Qu, Ru = np.linalg.qr(U)
    Qv, Rv = np.linalg.qr(V.T)
    P, s, Qt = np.linalg.svd(Ru@Rv.T, full_matrices=False)
    U = (Qu@P)*np.sqrt(s)
    V = np.sqrt(s)[:, None]*(Qt@Qv.T)
    assert U.shape == (128,32) and V.shape == (32,64)
    np.savez("/work/"+name+".npz", U=U.astype(np.float64), V=V.astype(np.float64))
    return U@V

def weighted_svd(name, covariance, metric):
    R, Ri = root(covariance)
    Q, Qi = root(metric)
    P, s, Vt = np.linalg.svd(Q@A@R, full_matrices=False)
    U = (Qi@P[:, :rank])*np.sqrt(s[:rank])
    V = np.sqrt(s[:rank])[:, None]*(Vt[:rank]@Ri)
    Ap = save_factor(name, U, V)
    print(name, "weighted discarded energy", float(np.sum(s[rank:]**2)),
          "relative Frobenius error", float(np.linalg.norm(Ap-A)/np.linalg.norm(A)))
    return Ap

candidates = {}
for name, cov, metric in [
    ("emp_hidden", C_emp, np.eye(128)),
    ("reg_hidden", C_reg, np.eye(128)),
    ("emp_head", C_emp, H),
    ("reg_head", C_reg, H),
    ("spatial_head", C_aug, H),
]:
    candidates[name] = weighted_svd(name, cov, metric)

# Preserve the full linear mean/log-variance head maps exactly.
# Spend the remaining 16 input directions on row-weighted hidden residuals.
R, Ri = root(C_reg)
_, sb, Vtb = np.linalg.svd(B@A@R, full_matrices=False)
q = int(np.sum(sb > 1e-10*sb[0]))
Q0 = Vtb[:q].T
P0 = Q0@Q0.T
residual = np.sqrt(np.diag(F))[:, None]*(A@R@(np.eye(64)-P0))
_, _, Vr = np.linalg.svd(residual, full_matrices=False)
Q1 = Vr[:rank-q].T
Qall = np.concatenate([Q0, Q1], axis=1)
Qall, _ = np.linalg.qr(Qall)
Ap = save_factor("exact_heads", A@R@Qall, Qall.T@Ri)
candidates["exact_heads"] = Ap
print("exact_heads linear-head residual", np.linalg.norm(B@(Ap-A)))
print("effective covariance dimension", effdim, "shrinkage", alpha, "ridge", ridge)

# Weight-only audit statistics; these are not activation or output measurements.
for name, Ap in candidates.items():
    E = Ap-A
    print(name, "empirical preactivation energy", np.trace(E@C@E.T),
          "regularized head-metric energy", np.trace(H@E@C_reg@E.T))

np.savez("/work/design_statistics.npz", C_emp=C_emp, C_reg=C_reg, C_aug=C_aug,
         H=H, F=F, alpha=alpha, ridge=ridge)
X = Z["X_cal"]
for i in range(4):
    np.save(f"/work/cal_{i}.npy", X[16*i:16*(i+1)])
print("Candidates saved:", list(candidates))
