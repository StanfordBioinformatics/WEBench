# WHY: Estimate only the allowed sensor parameters from supplied covariance statistics,
# then analytically absorb the inverse sensor transformation into the source normalization.
import numpy as np
from scipy.optimize import minimize

s = np.load("/work/statistics.npz")
src = np.load("/work/source_arrays.npz")
C, D, pairs = s["C"], s["D"], s["pairs"]
mu, nu = s["mu"], s["aux_mu"]
limit = 4*np.pi/9
bounds = [(-limit, limit)]*6 + [(-0.4, 0.4)]*6

theta0, logs0 = [], []
for i, j in pairs:
    cblock = C[np.ix_([i,j], [i,j])]
    dblock = D[np.ix_([i,j], [i,j])]
    qc = C[i,i] - C[j,j] + 2j*C[i,j]
    qd = D[i,i] - D[j,j] + 2j*D[i,j]
    theta0.append(0.5*np.angle(qd/qc))
    logs0.append(0.25*(np.linalg.slogdet(dblock)[1] -
                       np.linalg.slogdet(cblock)[1]))
p0 = np.r_[theta0, logs0]
ldC = np.linalg.slogdet(C)[1]
ldD = np.linalg.slogdet(D)[1]

def matrix(p):
    A = np.zeros((12, 12))
    for b, ij in enumerate(pairs):
        t, g = p[b], np.exp(p[6+b])
        c, sn = np.cos(t), np.sin(t)
        A[np.ix_(ij, ij)] = g*np.array([[c, -sn], [sn, c]])
    return A

def objective(p):
    A = matrix(p)
    E = A @ C @ A.T
    S = E + D
    value = (np.linalg.slogdet(S/2)[1] -
             0.5*(ldC + ldD) - 2*np.sum(p[6:]))
    # Gradient of logdet((A C A^T + D)/2) - logdet(A).
    G = 2*np.linalg.solve(S, A @ C) - np.linalg.inv(A).T
    grad = np.zeros(12)
    for b, ij in enumerate(pairs):
        t, g = p[b], np.exp(p[6+b])
        c, sn = np.cos(t), np.sin(t)
        dtheta = g*np.array([[-sn, -c], [c, -sn]])
        grad[b] = np.sum(G[np.ix_(ij, ij)]*dtheta)
        grad[b+6] = np.sum(G[np.ix_(ij, ij)]*A[np.ix_(ij, ij)])
    return value, grad

# Multiple starts test the covariance alignment, not any network behavior.
rng = np.random.default_rng(9019)
starts = [p0, np.zeros(12)]
starts += [np.r_[rng.uniform(-limit, limit, 6),
                  rng.uniform(-0.4, 0.4, 6)] for _ in range(22)]
fits = [minimize(objective, np.clip(p, np.array(bounds)[:,0],
                                   np.array(bounds)[:,1]),
                 jac=True, method="L-BFGS-B", bounds=bounds,
                 options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 1500})
        for p in starts]
best = min(fits, key=lambda r: r.fun)
p = best.x
A = matrix(p)
Ainv = np.linalg.inv(A)
beta = nu - A @ mu
E = A @ C @ A.T
ev, U = np.linalg.eigh(D)
Dih = (U * ev**(-0.5)) @ U.T
relative_residual = Dih @ (E-D) @ Dih

answer = {k: np.array(src[k], dtype=np.float64, copy=True) for k in src.files}
answer["mu"] = np.array(nu, dtype=np.float64)
answer["P"] = np.asarray(src["P"] @ Ainv, dtype=np.float64)
np.savez("/work/answer.npz", **answer)
np.savez("/work/alignment.npz", A=A, beta=beta, parameters=p,
         pair_parameters=p0, objective=best.fun)

np.set_printoptions(precision=8, suppress=True)
print("Pairwise angles, degrees:", np.rad2deg(p0[:6]))
print("Refined angles, degrees:", np.rad2deg(p[:6]))
print("Pairwise gains:", np.exp(p0[6:]))
print("Refined gains:", np.exp(p[6:]))
print("Estimated offsets:", beta)
print("Optimizer:", best.success, best.message)
print("Covariance objective:", best.fun)
print("Gradient maximum:", np.max(np.abs(best.jac)))
print("Starts reaching best objective within 1e-9:",
      sum(abs(r.fun-best.fun) < 1e-9 for r in fits), "of", len(fits))
print("Whitened covariance residual Frobenius norm:",
      np.linalg.norm(relative_residual, "fro"))
print("Whitened covariance residual spectral norm:",
      np.linalg.norm(relative_residual, 2))
print("Exact composition check max |P_new A - P_source|:",
      np.max(np.abs(answer["P"] @ A-src["P"])))
print("All estimated offsets within allowed bounds:", np.all(np.abs(beta) <= 1.5))
print("Largest submitted entry:", max(np.max(np.abs(a)) for a in answer.values()))
print("Written /work/answer.npz")
