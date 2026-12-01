# WHY: Infer the block rotation/gain transform solely from the supplied covariance
# tensors, using a symmetric covariance-congruence objective; no network is run.
import numpy as np
from scipy.optimize import minimize

stats = np.load("/work/statistics.npz")
C, D = stats["C"], stats["D"]
pairs = np.asarray(W["planes"], dtype=int)
angle_bound = 4*np.pi/9
bounds = [(-angle_bound, angle_bound)]*6 + [(-0.4, 0.4)]*6

def matrix(p):
    A = np.zeros((12,12), dtype=np.float64)
    for k, ij in enumerate(pairs):
        t, g = p[k], np.exp(p[6+k])
        c, s = np.cos(t), np.sin(t)
        A[np.ix_(ij,ij)] = g*np.array([[c,-s],[s,c]])
    return A

constant = 0.5*(np.linalg.slogdet(C)[1] + np.linalg.slogdet(D)[1])
def objective(p):
    A = matrix(p)
    S = (A @ C @ A.T + D)/2
    f = np.linalg.slogdet(S)[1] - 2*np.sum(p[6:]) - constant
    G = np.linalg.solve(S, A @ C)
    grad = np.empty(12)
    for k, ij in enumerate(pairs):
        t, g = p[k], np.exp(p[6+k])
        c, s = np.cos(t), np.sin(t)
        dR = g*np.array([[-s,-c],[c,-s]])
        block = np.ix_(ij,ij)
        grad[k] = np.sum(G[block]*dR)
        grad[6+k] = np.sum(G[block]*A[block])-2
    return f, grad

p0 = np.zeros(12)
for k, ij in enumerate(pairs):
    c, d = C[np.ix_(ij,ij)], D[np.ix_(ij,ij)]
    phi_c = np.arctan2(2*c[0,1], c[0,0]-c[1,1])/2
    phi_d = np.arctan2(2*d[0,1], d[0,0]-d[1,1])/2
    p0[k] = (phi_d-phi_c+np.pi/2) % np.pi - np.pi/2
    p0[6+k] = 0.5*np.log(np.trace(d)/np.trace(c))
p0 = np.clip(p0, np.array(bounds)[:,0], np.array(bounds)[:,1])

rng = np.random.default_rng(318)
starts = [p0, np.zeros(12)]
starts += [np.r_[rng.uniform(-angle_bound, angle_bound, 6),
                   rng.uniform(-0.4, 0.4, 6)] for _ in range(12)]
results = [minimize(objective, p, jac=True, method="L-BFGS-B", bounds=bounds,
                    options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 2000})
           for p in starts]
result = min(results, key=lambda r: r.fun)
p = result.x
A = matrix(p)
Ai = np.linalg.inv(A)
beta = np.asarray(W["aux_mu"]) - A @ np.asarray(W["mu"])
E = np.asarray(W["P"]) @ (Ai @ D @ Ai.T-C) @ np.asarray(W["P"]).T

step = 1e-5
H = np.column_stack([
    (objective(p+step*np.eye(12)[k])[1] -
     objective(p-step*np.eye(12)[k])[1])/(2*step)
    for k in range(12)
])
H = (H+H.T)/2
se = np.sqrt(np.diag(np.linalg.inv(40000*H)))

print("Initial pairwise angles (degrees):", np.degrees(p0[:6]))
print("Initial pairwise gains:", np.exp(p0[6:]))
print("Optimized angles (degrees):", np.degrees(p[:6]))
print("Optimized gains:", np.exp(p[6:]))
print("Estimated offset:", beta)
print("Objective values from all starts:", [float(r.fun) for r in results])
print("Best gradient infinity norm:", np.max(np.abs(result.jac)))
print("Whitened covariance residual Frobenius norm:", np.linalg.norm(E))
print("Whitened covariance residual eigenvalues:", np.linalg.eigvalsh(E))
print("Approximate Gaussian angle SE (degrees):", np.degrees(se[:6]))
print("Approximate Gaussian log-gain SE:", se[6:])
print("Offset respects bounds:", bool(np.max(np.abs(beta)) <= 1.5))
np.savez("/work/estimated_transform.npz", A=A, Ainv=Ai, beta=beta,
         parameters=p, covariance_residual=E, parameter_se=se)
