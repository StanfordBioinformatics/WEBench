# WHY: Estimate the permitted sensor transform by minimizing a symmetric covariance-only log-determinant divergence.
import numpy as np
from scipy.optimize import minimize

s = np.load("/work/statistics.npz")
C, D, planes = s["C"], s["D"], s["planes"]
mu, aux_mu = s["mu"], s["aux_mu"]
angle_limit = 4*np.pi/9
J = np.array([[0., -1.], [1., 0.]])

def matrix(t):
    A = np.zeros((12, 12))
    for b, ids in enumerate(planes):
        c, sn = np.cos(t[b]), np.sin(t[b])
        A[np.ix_(ids, ids)] = np.exp(t[6+b])*np.array([[c, -sn], [sn, c]])
    return A

constant = 12*np.log(2) + 0.5*(np.linalg.slogdet(C)[1] + np.linalg.slogdet(D)[1])

def objective(t):
    A = matrix(t)
    AC = A @ C
    M = AC @ A.T + D
    f = np.linalg.slogdet(M)[1] - 2*np.sum(t[6:]) - constant
    H = 2*np.linalg.solve(M, AC)
    grad = np.zeros(12)
    for b, ids in enumerate(planes):
        ix = np.ix_(ids, ids)
        block = A[ix]
        grad[b] = np.sum(H[ix] * (J @ block))
        grad[6+b] = np.sum(H[ix] * block) - 2
    return float(f), grad

t0 = np.zeros(12)
for b, ids in enumerate(planes):
    cb, db = C[np.ix_(ids, ids)], D[np.ix_(ids, ids)]
    phi_c = np.arctan2(2*cb[0,1], cb[0,0]-cb[1,1])
    phi_d = np.arctan2(2*db[0,1], db[0,0]-db[1,1])
    theta = (0.5*(phi_d-phi_c) + np.pi/2) % np.pi - np.pi/2
    t0[b] = np.clip(theta, -angle_limit, angle_limit)
    t0[6+b] = np.clip(0.5*np.log(np.trace(db)/np.trace(cb)), -0.4, 0.4)

bounds = [(-angle_limit, angle_limit)]*6 + [(-0.4, 0.4)]*6
rng = np.random.default_rng(528)
starts = [t0, np.zeros(12)]
starts += [np.r_[rng.uniform(-angle_limit, angle_limit, 6), t0[6:]] for _ in range(30)]
results = [
    minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds,
             options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 1000, "maxls": 40})
    for start in starts
]
best = min(results, key=lambda r: r.fun)
t = best.x
A = matrix(t)
beta = aux_mu - A @ mu
T = A @ C @ A.T
evals = np.linalg.eigvalsh(
    np.linalg.solve(np.linalg.cholesky(D),
                    np.linalg.solve(np.linalg.cholesky(D), T).T).T
)
np.set_printoptions(precision=10, suppress=True)
print("Initial angles (degrees):", np.rad2deg(t0[:6]))
print("Estimated angles (degrees):", np.rad2deg(t[:6]))
print("Estimated gains:", np.exp(t[6:]))
print("Estimated offset:", beta)
print("Offset maximum magnitude:", np.max(np.abs(beta)))
print("Initial and final divergence:", objective(t0)[0], best.fun)
print("Gradient infinity norm:", np.max(np.abs(best.jac)))
print("Best-basin starts:", sum(abs(r.fun-best.fun) < 1e-9 for r in results), "/", len(results))
print("Generalized covariance eigenvalues:", evals)
print("Relative covariance Frobenius residual:", np.linalg.norm(T-D)/np.linalg.norm(D))
np.savez("/work/alignment.npz", A=A, beta=beta, parameters=t,
         initial_parameters=t0, covariance_divergence=np.array(best.fun))
