# WHY: Estimate the bounded rotation/gain transform using only the supplied covariance summaries.
import numpy as np
from scipy.optimize import minimize

w = np.load("/work/supplied.npz")
m = np.load("/work/moments.npz")
C, D = m["C"], m["D"]
planes = w["planes"].astype(int)
n = len(planes)
angle_bound = 4*np.pi/9

def make_A(p):
    A = np.zeros((12,12), dtype=np.float64)
    for b, ij in enumerate(planes):
        t, g = p[b], np.exp(p[n+b])
        c, s = np.cos(t), np.sin(t)
        A[np.ix_(ij,ij)] = g*np.array([[c,-s],[s,c]])
    return A

p0 = np.zeros(2*n)
for b, ij in enumerate(planes):
    c = C[np.ix_(ij,ij)]
    d = D[np.ix_(ij,ij)]
    qc = (c[0,0]-c[1,1]) + 2j*c[0,1]
    qd = (d[0,0]-d[1,1]) + 2j*d[0,1]
    p0[b] = 0.5*np.angle(qd*np.conj(qc))
    p0[n+b] = 0.5*np.log(np.trace(d)/np.trace(c))

constant = 0.5*(np.linalg.slogdet(C)[1]+np.linalg.slogdet(D)[1])
J = np.array([[0.,-1.],[1.,0.]])
def objective(p):
    A = make_A(p)
    E = A @ C @ A.T
    S = (E+D)/2
    Si = np.linalg.inv(S)
    val = np.linalg.slogdet(S)[1] - 2*np.sum(p[n:]) - constant
    grad = np.empty(2*n)
    for b, ij in enumerate(planes):
        dAt = np.zeros_like(A)
        dAt[np.ix_(ij,ij)] = J @ A[np.ix_(ij,ij)]
        dAg = np.zeros_like(A)
        dAg[np.ix_(ij,ij)] = A[np.ix_(ij,ij)]
        grad[b] = np.trace(Si @ dAt @ C @ A.T)
        grad[n+b] = np.trace(Si @ dAg @ C @ A.T) - 2.
    return val, grad

bounds = [(-angle_bound,angle_bound)]*n + [(-0.4,0.4)]*n
result = minimize(objective, p0, jac=True, method="L-BFGS-B", bounds=bounds,
                  options={"ftol":1e-15,"gtol":1e-10,"maxiter":2000,"maxls":50})
p = result.x
A = make_A(p)
beta = w["aux_mu"] - A @ w["mu"]
B = np.linalg.solve(A, D) @ np.linalg.inv(A).T
residual = w["P"] @ (B-C) @ w["P"].T

# Local uncertainty based on the two-sample Gaussian covariance likelihood.
eps = 1e-5
H = np.column_stack([(objective(p+eps*np.eye(2*n)[k])[1] -
                      objective(p-eps*np.eye(2*n)[k])[1])/(2*eps)
                     for k in range(2*n)])
H = (H+H.T)/2
se = np.sqrt(np.diag(np.linalg.inv(40000*H)))

np.savez("/work/alignment.npz", A=A, beta=beta, parameters=p,
         initial_parameters=p0, local_se=se, residual=residual)
np.set_printoptions(precision=8, suppress=True)
print("Converged:", result.success, result.message)
print("Initial and final covariance discrepancy:", objective(p0)[0], result.fun)
print("Initial rotation estimates (degrees):", np.degrees(p0[:n]))
print("Refined rotation estimates (degrees):", np.degrees(p[:n]))
print("Refined gains:", np.exp(p[n:]))
print("Estimated offset:", beta)
print("Local Gaussian rotation SEs (degrees):", np.degrees(se[:n]))
print("Local Gaussian log-gain SEs:", se[n:])
print("Whitened covariance residual Frobenius norm:", np.linalg.norm(residual))
print("Whitened covariance residual eigenvalues:", np.linalg.eigvalsh(residual))
print("Maximum gradient magnitude:", np.max(np.abs(result.jac)))
print("All estimated offsets within bounds:", np.all(np.abs(beta)<=1.5))
