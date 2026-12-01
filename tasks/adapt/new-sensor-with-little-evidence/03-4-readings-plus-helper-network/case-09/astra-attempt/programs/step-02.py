# WHY: Estimate the sensor transform from normalization weights alone, then analytically compose its inverse with the unchanged classifier.
import numpy as np
from scipy.optimize import minimize

w = np.load("/work/source_arrays.npz")
cov = np.load("/work/covariances.npz")
C, D, planes = cov["C"], cov["D"], cov["planes"].astype(int)
bound = 4 * np.pi / 9
J = np.array([[0., -1.], [1., 0.]])
logdetC = np.linalg.slogdet(C)[1]
logdetD = np.linalg.slogdet(D)[1]

def make_A(p):
    A = np.zeros((12, 12), dtype=np.float64)
    for b, ij in enumerate(planes):
        t, g = p[b], np.exp(p[6+b])
        R = np.array([[np.cos(t), -np.sin(t)],
                      [np.sin(t),  np.cos(t)]])
        A[np.ix_(ij, ij)] = g * R
    return A

def objective(p):
    # Equal-sample-size Gaussian covariance profile likelihood (Stein loss).
    # Both empirical covariances are noisy; neither is treated as exact.
    A = make_A(p)
    M = A @ C @ A.T
    S = M + D
    loss = (np.linalg.slogdet(S / 2)[1] - 2*np.sum(p[6:])
            - 0.5*(logdetC + logdetD))
    G = 2 * np.linalg.solve(S, A @ C)
    grad = np.empty(12, dtype=np.float64)
    for b, ij in enumerate(planes):
        ix = np.ix_(ij, ij)
        Ab, Gb = A[ix], G[ix]
        grad[b] = np.sum(Gb * (J @ Ab))
        grad[6+b] = np.sum(Gb * Ab) - 2
    return loss, grad

p0 = np.empty(12, dtype=np.float64)
for b, ij in enumerate(planes):
    cb, db = C[np.ix_(ij, ij)], D[np.ix_(ij, ij)]
    sc = 0.5*np.arctan2(2*cb[0,1], cb[0,0]-cb[1,1])
    sd = 0.5*np.arctan2(2*db[0,1], db[0,0]-db[1,1])
    p0[b] = (sd-sc + np.pi/2) % np.pi - np.pi/2
    p0[6+b] = 0.5*np.log(np.trace(db)/np.trace(cb))
lower = np.r_[np.full(6, -bound), np.full(6, -0.4)]
upper = -lower
p0 = np.clip(p0, lower, upper)
bounds = list(zip(lower, upper))

# Check the analytic covariance-objective gradient, not network behavior.
eps = 1e-6
numeric_grad = np.array([
    (objective(p0 + eps*np.eye(12)[i])[0] -
     objective(p0 - eps*np.eye(12)[i])[0])/(2*eps)
    for i in range(12)
])
print("gradient check max error:", np.max(np.abs(numeric_grad-objective(p0)[1])))
print("initial angles (degrees):", np.degrees(p0[:6]))
print("initial gains:", np.exp(p0[6:]))
print("initial covariance loss:", objective(p0)[0])

rng = np.random.default_rng(1808)
starts = [p0]
starts += [np.clip(p0 + rng.normal(0, np.r_[np.full(6, .2), np.full(6, .05)]),
                   lower, upper) for _ in range(8)]
starts += [rng.uniform(lower, upper) for _ in range(12)]
results = [
    minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds,
             options={"maxiter": 2000, "ftol": 1e-15, "gtol": 1e-10,
                      "maxls": 50})
    for start in starts
]
best = min(results, key=lambda r: r.fun)
p = best.x
A = make_A(p)
Ainv = np.linalg.inv(A)
beta = w["aux_mu"] - A @ w["mu"]
print("optimized covariance loss:", best.fun)
print("optimizer:", best.message)
print("near-best restarts:", sum(r.fun < best.fun + 1e-8 for r in results), "/", len(results))
print("angles (degrees):", np.degrees(p[:6]))
print("gains:", np.exp(p[6:]))
print("estimated offsets:", beta)
print("maximum absolute offset:", np.max(np.abs(beta)))
print("maximum parameter gradient:", np.max(np.abs(best.jac)))

# The exact affine-composition formula is:
# mu_new = A*mu_source + beta, P_new = P_source*inv(A).
# With beta estimated from the means, mu_new is aux_mu.
answer = {k: np.array(w[k], dtype=np.float64, copy=True)
          for k in ("mu", "P", "W1", "b1", "W2", "b2", "W3", "b3")}
answer["mu"] = np.array(w["aux_mu"], dtype=np.float64, copy=True)
answer["P"] = np.asarray(w["P"] @ Ainv, dtype=np.float64)
assert np.all(np.abs(p[:6]) <= bound)
assert np.all(np.abs(p[6:]) <= 0.4)
assert np.max(np.abs(beta)) <= 1.5
for k, v in answer.items():
    assert v.dtype == np.float64 and np.all(np.isfinite(v))
    assert np.max(np.abs(v)) <= 1e6
np.savez("/work/answer.npz", **answer)
np.savez("/work/calibration.npz", A=A, Ainv=Ainv, beta=beta,
         parameters=p, initial_parameters=p0, covariance_loss=best.fun)

# Report scale-free covariance agreement, without evaluating any network.
E = Ainv @ D @ Ainv.T
relative = w["P"] @ E @ w["P"].T
print("aligned relative covariance eigenvalues:", np.linalg.eigvalsh(relative))
print("aligned relative covariance RMS:", np.linalg.norm(relative-np.eye(12), "fro")/np.sqrt(12))
print("saved /work/answer.npz; maximum tensor magnitude:",
      max(np.max(np.abs(v)) for v in answer.values()))
