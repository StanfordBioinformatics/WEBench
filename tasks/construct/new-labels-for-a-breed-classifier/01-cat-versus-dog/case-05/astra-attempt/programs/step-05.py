# WHY: Derive and inspect a nuisance-suppressed species contrast entirely from breed-weight differences.
import numpy as np
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
t = np.r_[np.full(6,1/6), np.full(14,-1/14)]
H = np.zeros((20,20))
H[:6,:6] = np.eye(6) - np.ones((6,6))/6
H[6:,6:] = np.eye(14) - np.ones((14,14))/14
D = H @ A
v = t @ A
smax = np.linalg.svd(D, compute_uv=False)[0]
lam = 1/(smax*smax)
u = np.linalg.solve(np.eye(128) + lam*(D.T @ D), v)
c = t - lam*(H @ A @ u)
np.set_printoptions(precision=7, suppress=True, linewidth=160)
print("spectral nuisance scale:", smax*smax, "lambda:", lam)
print("pooling coefficients, cat:", c[:6], "dog:", -c[6:])
print("group sums:", c[:6].sum(), -c[6:].sum())
print("contrast identity error:", np.max(np.abs(c @ A-u)))
print("contrast norms:", np.linalg.norm(v), np.linalg.norm(u))
print("cosine to mean contrast:", v@u/(np.linalg.norm(v)*np.linalg.norm(u)))
print("coefficient sums before/after:", v.sum(), u.sum())
print("source-derived bias before/after:", t@b, c@b)
print("log class-count ratio:", np.log(6/14))
print("within-species response norm before/after:", np.linalg.norm(D@v), np.linalg.norm(D@u))
print("species centroid response difference before/after:", v@v, v@u)
print("regularized breed-weight projections:", (A-A.mean(0)) @ u)
