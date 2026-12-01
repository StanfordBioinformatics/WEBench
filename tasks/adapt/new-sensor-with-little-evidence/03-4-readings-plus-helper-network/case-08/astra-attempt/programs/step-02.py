# WHY: Estimate the sensor's rotations and gains from normalization weights only,
# using the symmetric two-sample Gaussian covariance likelihood.
import numpy as np
from scipy.optimize import minimize

s = np.load("/work/statistics.npz")
C, D, planes = s["C"], s["D"], s["planes"]
limit = 4*np.pi/9
J = np.array([[0., -1.], [1., 0.]])

theta0, logg0 = [], []
for p in planes:
    c, d = C[np.ix_(p,p)], D[np.ix_(p,p)]
    tc = 0.5*np.arctan2(2*c[0,1], c[0,0]-c[1,1])
    td = 0.5*np.arctan2(2*d[0,1], d[0,0]-d[1,1])
    theta0.append((td-tc+np.pi/2) % np.pi - np.pi/2)
    logg0.append(0.25*(np.linalg.slogdet(d)[1]-np.linalg.slogdet(c)[1]))
v0 = np.r_[np.clip(theta0, -limit, limit), np.clip(logg0, -0.4, 0.4)]

def make_A(v):
    A = np.zeros((12,12))
    for b,p in enumerate(planes):
        t, g = v[b], np.exp(v[6+b])
        A[np.ix_(p,p)] = g*np.array([[np.cos(t), -np.sin(t)],
                                    [np.sin(t), np.cos(t)]])
    return A

ldD = np.linalg.slogdet(D)[1]
def objective(v):
    A = make_A(v)
    M = A @ C @ A.T
    f = (np.linalg.slogdet((D+M)/2)[1]
         - 0.5*np.linalg.slogdet(M)[1] - 0.5*ldD)
    H = np.linalg.inv(D+M) - 0.5*np.linalg.inv(M)
    GA = 2*H @ A @ C
    grad = np.zeros(12)
    for b,p in enumerate(planes):
        ab = A[np.ix_(p,p)]
        gb = GA[np.ix_(p,p)]
        grad[b] = np.sum(gb*(ab@J))
        grad[6+b] = np.sum(gb*ab)
    return f, grad

bounds = [(-limit,limit)]*6 + [(-0.4,0.4)]*6
opt = minimize(objective, v0, method="L-BFGS-B", jac=True, bounds=bounds,
               options={"maxiter":1000, "ftol":1e-15, "gtol":1e-11,
                        "maxls":50})
A = make_A(opt.x)
beta = np.asarray(W["aux_mu"]) - A @ np.asarray(W["mu"])
M = A @ C @ A.T
Q = np.asarray(W["aux_P"])
E = Q @ M @ Q.T - np.eye(12)
print("initial angles (degrees):", np.rad2deg(v0[:6]))
print("refined angles (degrees):", np.rad2deg(opt.x[:6]))
print("gains:", np.exp(opt.x[6:]))
print("inferred offset:", beta)
print("optimization:", opt.success, opt.message)
print("initial and final objectives:", objective(v0)[0], opt.fun)
print("gradient norm:", np.linalg.norm(opt.jac))
print("whitened covariance residual eigenvalues:", np.linalg.eigvalsh(E))
print("whitened covariance residual Frobenius norm:", np.linalg.norm(E))
print("offset bound excess:", np.maximum(np.abs(beta)-1.5, 0))
np.savez("/work/sensor_estimate.npz", A=A, beta=beta, parameters=opt.x,
         initial_parameters=v0, objective=np.array(opt.fun), residual=E)
