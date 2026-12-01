# WHY: Estimate the permitted affine sensor transformation using only the
# normalization weights' covariance and mean statistics, not network behavior.
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import eigh

m = np.load("/work/moments.npz")
C, D, planes = m["C"], m["D"], m["planes"]
source_mu, target_mu = m["mu"], m["aux_mu"]
p = C.shape[0]
bound = 4*np.pi/9
initial_theta = []
initial_logg = []
for ij in planes:
    B = C[np.ix_(ij, ij)]
    E = D[np.ix_(ij, ij)]
    u = np.array([B[0,0]-B[1,1], 2*B[0,1]])
    v = np.array([E[0,0]-E[1,1], 2*E[0,1]])
    initial_theta.append(0.5*np.arctan2(u[0]*v[1]-u[1]*v[0], u @ v))
    initial_logg.append(0.5*np.log(np.trace(E)/np.trace(B)))
q0 = np.r_[initial_theta, initial_logg]
bounds = [(-bound, bound)]*6 + [(-0.4, 0.4)]*6

def matrix_and_derivatives(q):
    A = np.zeros((12,12))
    derivatives = [np.zeros((12,12)) for _ in range(12)]
    for b, ij in enumerate(planes):
        t, g = q[b], np.exp(q[6+b])
        c, s = np.cos(t), np.sin(t)
        block = g*np.array([[c,-s],[s,c]])
        A[np.ix_(ij,ij)] = block
        derivatives[b][np.ix_(ij,ij)] = g*np.array([[-s,-c],[c,-s]])
        derivatives[6+b][np.ix_(ij,ij)] = block
    return A, derivatives

ldC = np.linalg.slogdet(C)[1]
ldD = np.linalg.slogdet(D)[1]

def objective(q):
    A, derivatives = matrix_and_derivatives(q)
    M = A @ C @ A.T
    S = D + M
    invS = np.linalg.inv(S)
    # Symmetric log-determinant covariance discrepancy; it profiles out the
    # unknown shared population covariance for two equally sized samples.
    val = (np.linalg.slogdet(S)[1] - p*np.log(2)
           - 0.5*(ldC + ldD) - 2*np.sum(q[6:]))
    grad = np.empty(12)
    for k, dA in enumerate(derivatives):
        dM = dA @ C @ A.T + A @ C @ dA.T
        grad[k] = np.sum(invS.T * dM) - (2.0 if k >= 6 else 0.0)
    return val, grad

starts = [q0, np.r_[np.zeros(6), initial_logg]]
rng = np.random.default_rng(702)
for _ in range(6):
    q = q0 + np.r_[rng.normal(0,0.15,6), rng.normal(0,0.035,6)]
    starts.append(np.clip(q, [a for a,b in bounds], [b for a,b in bounds]))

results = []
for k, start in enumerate(starts):
    result = minimize(objective, start, method="L-BFGS-B", jac=True,
                      bounds=bounds,
                      options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 1500,
                               "maxls": 50})
    results.append(result)
    print("start", k, "objective", result.fun, "converged", result.success,
          "gradient max", np.max(np.abs(result.jac)))

best = min(results, key=lambda r: r.fun)
A, _ = matrix_and_derivatives(best.x)
beta = target_mu - A @ source_mu
M = A @ C @ A.T
evals = eigh(D, M, eigvals_only=True)
np.set_printoptions(precision=9, suppress=True)
print("initial angles (degrees):", np.degrees(q0[:6]))
print("estimated angles (degrees):", np.degrees(best.x[:6]))
print("estimated gains:", np.exp(best.x[6:]))
print("estimated beta:", beta)
print("max absolute beta:", np.max(np.abs(beta)))
print("covariance-relative eigenvalues:", evals)
print("relative Frobenius covariance residual:",
      np.linalg.norm(D-M, "fro")/np.linalg.norm(D, "fro"))
print("parameter spread between solutions:",
      np.max(np.abs(np.vstack([r.x for r in results]) - best.x), axis=0))
np.savez("/work/sensor_estimate.npz", A=A, beta=beta, parameters=best.x,
         initial_parameters=q0, objective=np.array(best.fun))
