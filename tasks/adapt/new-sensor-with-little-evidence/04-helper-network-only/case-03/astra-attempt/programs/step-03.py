# WHY: Estimate the structured sensor map using only the supplied covariances,
# with a symmetric two-sample covariance discrepancy and analytic derivatives.
import numpy as np
from scipy.optimize import minimize
from pathlib import Path

module = r'''
import numpy as np
from scipy.optimize import minimize

m = np.load("/work/moments.npz")
C, D, planes = m["C"], m["D"], m["planes"]
mu, nu = m["mu"], m["nu"]
angle_limit = 4*np.pi/9
bounds = [(-angle_limit, angle_limit)]*6 + [(-0.4, 0.4)]*6
J = np.array([[0., -1.], [1., 0.]])
constant = 12*np.log(2) + 0.5*(np.linalg.slogdet(C)[1]+np.linalg.slogdet(D)[1])

def make_A(p):
    A = np.zeros((12,12))
    for b, ids in enumerate(planes):
        t, a = p[b], p[6+b]
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        A[np.ix_(ids, ids)] = np.exp(a)*R
    return A

def objective(p):
    A = make_A(p)
    S = A@C@A.T
    f = np.linalg.slogdet(S+D)[1] - 2*np.sum(p[6:]) - constant
    G = 2*np.linalg.solve(S+D, A@C) - np.linalg.inv(A).T
    grad = np.empty(12)
    for b, ids in enumerate(planes):
        ab = A[np.ix_(ids, ids)]
        gb = G[np.ix_(ids, ids)]
        grad[b] = np.sum(gb*(J@ab))
        grad[6+b] = np.sum(gb*ab)
    return f, grad

def initial():
    p = np.zeros(12)
    for b, ids in enumerate(planes):
        c, d = C[np.ix_(ids,ids)], D[np.ix_(ids,ids)]
        phi_c = 0.5*np.arctan2(2*c[0,1], c[0,0]-c[1,1])
        phi_d = 0.5*np.arctan2(2*d[0,1], d[0,0]-d[1,1])
        p[b] = (phi_d-phi_c+np.pi/2) % np.pi-np.pi/2
        p[6+b] = 0.5*np.log(np.trace(d)/np.trace(c))
    return p
'''
Path("/work/covariance_alignment.py").write_text(module)
exec(module)

p0 = initial()
print("Block-only initial angles (degrees):", np.rad2deg(p0[:6]))
print("Block-only initial log gains:", p0[6:])
print("Initial covariance discrepancy:", objective(p0)[0])

# Check the analytic gradient using only covariance equations.
eps = 1e-6
numeric = np.array([(objective(p0+eps*np.eye(12)[j])[0]
                    -objective(p0-eps*np.eye(12)[j])[0])/(2*eps)
                   for j in range(12)])
print("Maximum gradient-check error:", np.max(np.abs(numeric-objective(p0)[1])))

opts = dict(ftol=1e-14, gtol=1e-10, maxiter=1000, maxls=50)
unconstrained = minimize(objective, p0, jac=True, method="BFGS",
                         options=dict(gtol=1e-10, maxiter=1000))
starts = [p0]
rng = np.random.default_rng(2718)
for _ in range(24):
    starts.append(np.r_[rng.uniform(-angle_limit, angle_limit, 6),
                        np.clip(p0[6:], -0.4, 0.4)])
results = [minimize(objective, q, jac=True, bounds=bounds,
                    method="L-BFGS-B", options=opts) for q in starts]
best = min(results, key=lambda r: r.fun)
A = make_A(best.x)
beta = nu-A@mu
print("Unconstrained angles:", np.rad2deg(unconstrained.x[:6]))
print("Unconstrained log gains:", unconstrained.x[6:])
print("Constrained objective values:", sorted(r.fun for r in results))
print("Chosen angles (degrees):", np.rad2deg(best.x[:6]))
print("Chosen log gains:", best.x[6:])
print("Chosen gains:", np.exp(best.x[6:]))
print("Estimated offset:", beta)
print("Offset bound satisfied:", np.max(np.abs(beta)) <= 1.5)
print("Optimizer status:", best.message)
E = np.linalg.inv(np.linalg.cholesky(D))
residual = E@(A@C@A.T-D)@E.T
print("Whitened covariance residual Frobenius norm:", np.linalg.norm(residual))
print("Whitened covariance residual eigenvalues:", np.linalg.eigvalsh(residual))
np.savez("/work/alignment.npz", p=best.x, A=A, beta=beta,
         objective=best.fun, p_initial=p0, p_unconstrained=unconstrained.x)
