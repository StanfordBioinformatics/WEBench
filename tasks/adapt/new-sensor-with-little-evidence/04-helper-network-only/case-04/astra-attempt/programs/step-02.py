# WHY: Estimate the sensor transform using only supplied means/covariances,
# then analytically compose its inverse with the unchanged source classifier.
import numpy as np
from scipy.optimize import minimize, check_grad
np.set_printoptions(precision=9, suppress=True, linewidth=140)

stats = np.load("/work/statistics.npz")
C, D, planes = stats["C"], stats["D"], stats["planes"]
mu, aux_mu = stats["mu"], stats["aux_mu"]
P, Q = np.asarray(W["P"]), np.asarray(W["aux_P"])
Pi = np.linalg.inv(P)
n = 12
theta_limit = 4*np.pi/9
bounds = [(-theta_limit, theta_limit)]*6 + [(-0.4, 0.4)]*6

def transform(p):
    A = np.zeros((12,12))
    derivatives = []
    J = np.array([[0.,-1.],[1.,0.]])
    for b, ij in enumerate(planes):
        t, gamma = p[b], p[6+b]
        R = np.array([[np.cos(t),-np.sin(t)],
                      [np.sin(t), np.cos(t)]])
        block = np.exp(gamma)*R
        A[np.ix_(ij,ij)] = block
        derivatives.append((block @ J, block))
    return A, derivatives

# Equal-sample symmetric log-determinant covariance discrepancy:
# logdet((D + A C A.T)/2) - (logdet D + logdet(A C A.T))/2.
# Evaluate in target-whitened coordinates for numerical stability.
const_logdet = 2*np.linalg.slogdet(Q)[1] + np.linalg.slogdet(C)[1]
def objective(p):
    A, deriv = transform(p)
    K = Q @ A @ Pi
    H = np.eye(n) + K @ K.T
    f = np.linalg.slogdet(H)[1] - 0.5*const_logdet - 2*np.sum(p[6:]) - n*np.log(2.)
    G = 2*Q.T @ np.linalg.solve(H,K) @ Pi.T
    grad = np.empty(12)
    for b, ij in enumerate(planes):
        Gb = G[np.ix_(ij,ij)]
        grad[b] = np.sum(Gb*deriv[b][0])
        grad[6+b] = np.sum(Gb*deriv[b][1]) - 2.
    return float(f), grad

p0 = np.empty(12)
for b, ij in enumerate(planes):
    cb, db = C[np.ix_(ij,ij)], D[np.ix_(ij,ij)]
    cv = complex(cb[0,0]-cb[1,1], 2*cb[0,1])
    dv = complex(db[0,0]-db[1,1], 2*db[0,1])
    p0[b] = np.clip(0.5*np.angle(dv/cv), -theta_limit, theta_limit)
    p0[6+b] = np.clip(0.5*np.log(np.trace(db)/np.trace(cb)), -0.4, 0.4)
print("Initial angles (radians):", p0[:6])
print("Initial gains:", np.exp(p0[6:]))
print("Objective gradient finite-difference error:",
      check_grad(lambda p: objective(p)[0], lambda p: objective(p)[1], p0))

# Multiple starts compare statistics-only objectives, never network behavior.
rng = np.random.default_rng(6023)
starts = [p0, np.zeros(12)]
for k in range(6):
    starts.append(np.clip(p0 + rng.normal(size=12)*np.r_[np.full(6,.15),np.full(6,.04)],
                          [b[0] for b in bounds], [b[1] for b in bounds]))
results = []
for p in starts:
    r = minimize(objective, p, jac=True, method="L-BFGS-B", bounds=bounds,
                 options={"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-10, "maxls": 50})
    results.append(r)
print("Covariance-fit objectives:", [float(r.fun) for r in results])
best = min(results, key=lambda r: r.fun)
A, _ = transform(best.x)
Ainv = np.linalg.inv(A)
beta = aux_mu - A @ mu
K = Q @ A @ Pi
print("Optimizer:", best.message)
print("Fitted angles (radians):", best.x[:6])
print("Fitted gains:", np.exp(best.x[6:]))
print("Estimated offset:", beta)
print("Maximum absolute offset:", np.max(np.abs(beta)))
print("Target-whitened fitted covariance eigenvalues:", np.linalg.eigvalsh(K@K.T))
print("Target-whitened covariance residual Frobenius norm:", np.linalg.norm(K@K.T-np.eye(12)))

# P_new (x' - mu_new) = P_source A_est^{-1} (x' - aux_mu).
answer = {name: np.array(W[name], dtype=np.float64, copy=True)
          for name in ("mu","P","W1","b1","W2","b2","W3","b3")}
answer["mu"] = np.array(aux_mu, dtype=np.float64)
answer["P"] = np.array(P @ Ainv, dtype=np.float64)
for name, a in answer.items():
    assert a.dtype == np.float64 and np.all(np.isfinite(a))
    assert np.max(np.abs(a)) <= 1e6
np.savez("/work/answer.npz", **answer)
np.savez("/work/alignment.npz", A=A, beta=beta, params=best.x,
         objective=np.array(best.fun), init=p0)

# Verify the intended affine composition by matrix identities, not by running a network.
print("Inverse-transform matrix identity residual:",
      np.linalg.norm(answer["P"] @ A - P))
print("Affine-centering identity residual:",
      np.linalg.norm(answer["P"] @ (beta-answer["mu"]) + P @ mu))
print("Saved /work/answer.npz")
