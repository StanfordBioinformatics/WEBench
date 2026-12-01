# WHY: Estimate the physical sensor map using only stored covariance tensors, then analytically undo it in preprocessing.
import numpy as np
from scipy.optimize import minimize

e = np.load("/work/evidence.npz")
m = np.load("/work/moments.npz")
C, D, planes = m["C"], m["D"], m["planes"]
angle_limit = 4*np.pi/9

initial = np.zeros(12)
for b, pair in enumerate(planes):
    cb = C[np.ix_(pair, pair)]
    db = D[np.ix_(pair, pair)]
    vc = np.linalg.eigh(cb)[1][:, -1]
    vd = np.linalg.eigh(db)[1][:, -1]
    t = np.arctan2(vc[0]*vd[1] - vc[1]*vd[0], vc @ vd)
    initial[b] = (t + np.pi/2) % np.pi - np.pi/2
    initial[6+b] = 0.25*(np.linalg.slogdet(db)[1] - np.linalg.slogdet(cb)[1])

def matrix_and_derivatives(p):
    A = np.zeros((12,12))
    derivs = []
    J = np.array([[0.,-1.],[1.,0.]])
    for b, pair in enumerate(planes):
        t, g = p[b], np.exp(p[6+b])
        block = g*np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        ix = np.ix_(pair, pair)
        A[ix] = block
        dt = np.zeros_like(A)
        dl = np.zeros_like(A)
        dt[ix] = J @ block
        dl[ix] = block
        derivs.append((dt,dl))
    return A, derivs

# Symmetric log-determinant covariance discrepancy. It treats both
# 40,000-case empirical covariance matrices as noisy moment estimates.
ldC = np.linalg.slogdet(C)[1]
ldD = np.linalg.slogdet(D)[1]
def objective(p):
    A, derivs = matrix_and_derivatives(p)
    S = A @ C @ A.T
    T = S+D
    invT = np.linalg.inv(T)
    value = np.linalg.slogdet(T/2)[1] - .5*(ldC+4*np.sum(p[6:])) - .5*ldD
    grad = np.zeros(12)
    for b, (dt, dl) in enumerate(derivs):
        for j, da in ((b,dt),(6+b,dl)):
            ds = da @ C @ A.T + A @ C @ da.T
            grad[j] = np.sum(invT.T*ds)
        grad[6+b] -= 2
    return value, grad

bounds = [(-angle_limit,angle_limit)]*6 + [(-.4,.4)]*6
initial = np.array([np.clip(v,*bound) for v,bound in zip(initial,bounds)])
fit = minimize(objective, initial, jac=True, method="L-BFGS-B",
               bounds=bounds, options={"ftol":1e-15,"gtol":1e-11,"maxiter":1000,
                                       "maxls":50})
A, _ = matrix_and_derivatives(fit.x)
Ai = np.linalg.inv(A)
beta = e["aux_mu"] - A @ e["mu"]
relative = e["P"] @ Ai @ D @ Ai.T @ e["P"].T
print("Optimizer:", fit.success, fit.message)
print("Initial angles (degrees):", np.rad2deg(initial[:6]))
print("Estimated angles (degrees):", np.rad2deg(fit.x[:6]))
print("Estimated gains:", np.exp(fit.x[6:]))
print("Estimated offset:", beta)
print("Covariance discrepancy:", objective(initial)[0], "->", fit.fun)
print("Maximum gradient magnitude:", np.max(np.abs(fit.jac)))
print("Aligned covariance eigenvalues:", np.linalg.eigvalsh(relative))
print("Aligned covariance residual Frobenius norm:", np.linalg.norm(relative-np.eye(12)))
print("Offset within stated bounds:", np.all(np.abs(beta)<=1.5))

names = ["mu","P","W1","b1","W2","b2","W3","b3"]
answer = {k: np.array(e[k],dtype=np.float64,copy=True) for k in names}
answer["mu"] = np.array(e["aux_mu"],dtype=np.float64)
answer["P"] = np.asarray(e["P"] @ Ai,dtype=np.float64)
np.savez("/work/answer.npz", **answer)
np.savez("/work/sensor_estimate.npz", A=A, beta=beta, parameters=fit.x,
         initial=initial, covariance_relative=relative)
print("Saved /work/answer.npz")
print("Maximum submitted magnitude:", max(np.max(np.abs(v)) for v in answer.values()))
