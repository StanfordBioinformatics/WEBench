# WHY: Estimate the sensor transform from normalization covariances only, using the allowed block structure.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=9, suppress=True, linewidth=150)
M = np.load("/work/moments.npz")
C, D, pairs = M["C"], M["D"], M["pairs"]
m, mp = W["mu"], W["aux_mu"]
J2 = np.array([[0., -1.], [1., 0.]])
limit = 4*np.pi/9
bounds = [(-limit, limit)]*6 + [(-.4, .4)]*6

def matrix(p):
    A = np.zeros((12,12))
    for k, idx in enumerate(pairs):
        t, l = p[k], p[6+k]
        r = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        A[np.ix_(idx,idx)] = np.exp(l)*r
    return A

constant = .5*(np.linalg.slogdet(C)[1]+np.linalg.slogdet(D)[1])+12*np.log(2)
def objective(p):
    A = matrix(p)
    K = A @ C @ A.T + D
    val = np.linalg.slogdet(K)[1] - 2*np.sum(p[6:]) - constant
    GA = 2*np.linalg.solve(K, A@C)
    grad = np.empty(12)
    for k,idx in enumerate(pairs):
        block = A[np.ix_(idx,idx)]
        gb = GA[np.ix_(idx,idx)]
        grad[k] = np.sum(gb*(J2@block))
        grad[6+k] = np.sum(gb*block)-2
    return val, grad

p0 = np.zeros(12)
for k,idx in enumerate(pairs):
    cb, db = C[np.ix_(idx,idx)], D[np.ix_(idx,idx)]
    zc = cb[0,0]-cb[1,1]+2j*cb[0,1]
    zd = db[0,0]-db[1,1]+2j*db[0,1]
    p0[k] = np.clip(.5*np.angle(zd/zc), -limit, limit)
    p0[6+k] = np.clip(.25*(np.linalg.slogdet(db)[1]-np.linalg.slogdet(cb)[1]), -.4, .4)
result = minimize(objective, p0, jac=True, bounds=bounds, method="L-BFGS-B",
                  options={"ftol":1e-15, "gtol":1e-11, "maxiter":2000, "maxls":40})
A = matrix(result.x)
beta = mp-A@m
Ai = np.linalg.inv(A)
E = W["P"] @ (Ai@D@Ai.T-C) @ W["P"].T
print("initial angles (degrees):", np.rad2deg(p0[:6]))
print("initial gains:", np.exp(p0[6:]))
print("optimized angles (degrees):", np.rad2deg(result.x[:6]))
print("optimized gains:", np.exp(result.x[6:]))
print("optimizer:", result.success, result.message, "gradient max", np.max(np.abs(result.jac)))
print("covariance objective, initial/final:", objective(p0)[0], result.fun)
print("implied offsets:", beta)
print("offset bound violations:", np.maximum(np.abs(beta)-1.5,0))
print("whitened covariance residual Frobenius norm:", np.linalg.norm(E))
print("whitened covariance residual eigenvalues:", np.linalg.eigvalsh(E))
print("Gaussian two-sample covariance discrepancy (66 nominal df):", 2*40000*result.fun)
np.savez("/work/transform_cov.npz", p=result.x, p0=p0, A=A, beta=beta, E=E)
