# WHY: Estimate the permitted sensor transform from covariance summaries only,
# using a two-sample Gaussian covariance likelihood; no network is evaluated.
import numpy as np
from scipy.optimize import minimize

s = np.load("/work/statistics.npz")
C, D, planes = s["C"], s["D"], s["planes"]
limit = 4*np.pi/9

def matrix(t):
    A = np.zeros((12,12))
    for b, ij in enumerate(planes):
        a, g = t[b], np.exp(t[6+b])
        co, si = np.cos(a), np.sin(a)
        A[np.ix_(ij,ij)] = g*np.array([[co,-si],[si,co]])
    return A

def objective(t, gradient=True):
    A = matrix(t)
    M = D + A @ C @ A.T
    f = np.linalg.slogdet(M/2)[1] - 2*np.sum(t[6:])
    if not gradient:
        return f
    H = 2*np.linalg.solve(M, A @ C)
    grad = np.zeros(12)
    J = np.array([[0.,-1.],[1.,0.]])
    for b, ij in enumerate(planes):
        ab = A[np.ix_(ij,ij)]
        hb = H[np.ix_(ij,ij)]
        grad[b] = np.sum(hb * (ab @ J))
        grad[6+b] = np.sum(hb * ab)-2
    return f, grad

t0 = np.zeros(12)
for b, ij in enumerate(planes):
    c, d = C[np.ix_(ij,ij)], D[np.ix_(ij,ij)]
    ac = complex(c[0,0]-c[1,1], 2*c[0,1])
    ad = complex(d[0,0]-d[1,1], 2*d[0,1])
    t0[b] = 0.5*np.angle(ad/ac)
    t0[6+b] = 0.25*(np.linalg.slogdet(d)[1]-np.linalg.slogdet(c)[1])

bounds = [(-limit,limit)]*6 + [(-0.4,0.4)]*6
r = minimize(objective, t0, method="L-BFGS-B", jac=True, bounds=bounds,
             options={"ftol":1e-15, "gtol":1e-11, "maxiter":2000})
A = matrix(r.x)
beta = s["aux_mu"] - A @ s["mu"]
Dback = np.linalg.solve(A, D) @ np.linalg.inv(A).T
P = np.asarray(W["P"])
residual = P @ (Dback-C) @ P.T

eps = 1e-5
Hess = np.column_stack([
    (objective(r.x+eps*np.eye(12)[k])[1] -
     objective(r.x-eps*np.eye(12)[k])[1])/(2*eps)
    for k in range(12)])
Hess = (Hess+Hess.T)/2
se = np.sqrt(np.diag(np.linalg.inv(40000*Hess)))

print("Optimization:", r.success, r.message)
print("Gradient infinity norm:", np.max(np.abs(r.jac)))
print("Initial angles (degrees):", np.degrees(t0[:6]))
print("Refined angles (degrees):", np.degrees(r.x[:6]))
print("Gains:", np.exp(r.x[6:]))
print("Offsets:", beta)
print("Approximate Gaussian angle SE (degrees):", np.degrees(se[:6]))
print("Approximate Gaussian log-gain SE:", se[6:])
print("Whitened covariance residual Frobenius norm:", np.linalg.norm(residual))
print("Whitened covariance residual eigenvalues:", np.linalg.eigvalsh(residual))
print("All parameter bounds satisfied:",
      np.max(np.abs(r.x[:6])) <= limit,
      np.max(np.abs(r.x[6:])) <= .4,
      np.max(np.abs(beta)) <= 1.5)
np.savez("/work/transform.npz", A=A, beta=beta, parameters=r.x,
         initial=t0, covariance_residual=residual, hessian=Hess)
