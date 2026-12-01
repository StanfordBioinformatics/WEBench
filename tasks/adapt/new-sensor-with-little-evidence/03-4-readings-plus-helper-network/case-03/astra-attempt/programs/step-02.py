# WHY: Estimate the sensor transform using only the two stored covariance
# matrices, minimizing a symmetric log-determinant covariance discrepancy.
# This does not evaluate either network or use behavioral targets.
import numpy as np
from scipy.optimize import minimize

s = np.load("/work/statistics.npz")
C, D, planes = s["C"], s["D"], s["planes"]
mu, amu = s["mu"], s["aux_mu"]
ldC, ldD = np.linalg.slogdet(C)[1], np.linalg.slogdet(D)[1]
angles = []
loggains = []
for ij in planes:
    U, V = C[np.ix_(ij, ij)], D[np.ix_(ij, ij)]
    u = complex(U[0,0]-U[1,1], 2*U[0,1])
    v = complex(V[0,0]-V[1,1], 2*V[0,1])
    angles.append(0.5*np.angle(v*np.conj(u)))
    loggains.append(0.25*(np.linalg.slogdet(V)[1]-np.linalg.slogdet(U)[1]))
t0 = np.r_[angles, loggains]
limit = 4*np.pi/9
bounds = [(-limit, limit)]*6 + [(-0.4, 0.4)]*6

def inverse_transform(t):
    B = np.zeros((12,12))
    for b, ij in enumerate(planes):
        c, sn, r = np.cos(t[b]), np.sin(t[b]), np.exp(-t[6+b])
        B[np.ix_(ij,ij)] = r*np.array([[c,sn],[-sn,c]])
    return B

def objective(t):
    B = inverse_transform(t)
    E = B @ D @ B.T
    H = C + E
    value = (np.linalg.slogdet(H)[1] - 12*np.log(2)
             - 0.5*(ldC+ldD) + 2*np.sum(t[6:]))
    gradB = 2*np.linalg.solve(H, B @ D)
    grad = np.zeros(12)
    J = np.array([[0.,-1.],[1.,0.]])
    for b, ij in enumerate(planes):
        block = B[np.ix_(ij,ij)]
        gb = gradB[np.ix_(ij,ij)]
        grad[b] = np.sum(gb*(-J@block))
        grad[6+b] = -np.sum(gb*block)+2
    return value, grad

print("initial angles (degrees):", np.rad2deg(t0[:6]))
print("initial gains:", np.exp(t0[6:]))
print("initial discrepancy:", objective(t0)[0])
lo = np.array([b[0] for b in bounds])
hi = np.array([b[1] for b in bounds])
fit = minimize(objective, np.clip(t0,lo,hi), jac=True, method="L-BFGS-B",
               bounds=bounds,
               options={"ftol":1e-15, "gtol":1e-11, "maxiter":1000, "maxls":50})
t = fit.x
B = inverse_transform(t)
A = np.linalg.inv(B)
beta = amu - A @ mu
E = B @ D @ B.T
P = np.asarray(W["P"])
residual = P @ (E-C) @ P.T
print("optimizer:", fit.success, fit.message, "iterations:", fit.nit)
print("angles (degrees):", np.rad2deg(t[:6]))
print("log gains:", t[6:])
print("gains:", np.exp(t[6:]))
print("offset estimate:", beta)
print("largest absolute offset:", np.max(np.abs(beta)))
print("final discrepancy:", fit.fun)
print("gradient:", fit.jac)
print("whitened covariance residual Frobenius norm:", np.linalg.norm(residual))
print("whitened covariance residual eigenvalues:", np.linalg.eigvalsh(residual))
np.savez("/work/transform.npz", A=A, B=B, beta=beta, parameters=t,
         initial_parameters=t0, discrepancy=fit.fun)
