# WHY: Estimate the allowed sensor transform using only stored covariance weights, then analytically invert it in the input normalization.
import numpy as np
from scipy.optimize import minimize

w = np.load("/work/evidence.npz")
m = np.load("/work/moments.npz")
C, D, planes = m["C"], m["D"], m["planes"]
angle_bound = 4*np.pi/9
bounds = [(-angle_bound, angle_bound)]*6 + [(-0.4, 0.4)]*6
logdet_D = np.linalg.slogdet(D)[1]

def transform(v):
    A = np.zeros((12,12))
    for b, ij in enumerate(planes):
        t, g = v[b], np.exp(v[6+b])
        c, s = np.cos(t), np.sin(t)
        A[np.ix_(ij,ij)] = g*np.array([[c,-s],[s,c]])
    return A

def objective(v):
    A = transform(v)
    E = A @ C @ A.T
    M = (E + D)/2
    f = (np.linalg.slogdet(M)[1]
         - 0.5*np.linalg.slogdet(E)[1] - 0.5*logdet_D)
    GA = (np.linalg.inv(M) - np.linalg.inv(E)) @ A @ C
    grad = np.empty(12)
    for b, ij in enumerate(planes):
        t, g = v[b], np.exp(v[6+b])
        c, s = np.cos(t), np.sin(t)
        dtheta = g*np.array([[-s,-c],[c,-s]])
        block_grad = GA[np.ix_(ij,ij)]
        grad[b] = np.sum(block_grad*dtheta)
        grad[6+b] = np.sum(block_grad*A[np.ix_(ij,ij)])
    return f, grad

v0 = np.zeros(12)
for b, ij in enumerate(planes):
    cb, db = C[np.ix_(ij,ij)], D[np.ix_(ij,ij)]
    phi_c = 0.5*np.arctan2(2*cb[0,1], cb[0,0]-cb[1,1])
    phi_d = 0.5*np.arctan2(2*db[0,1], db[0,0]-db[1,1])
    t = (phi_d-phi_c+np.pi/2) % np.pi - np.pi/2
    v0[b] = np.clip(t, -angle_bound, angle_bound)
    v0[6+b] = np.clip(0.25*(np.linalg.slogdet(db)[1]
                                -np.linalg.slogdet(cb)[1]), -0.4, 0.4)

result = minimize(objective, v0, jac=True, method="L-BFGS-B", bounds=bounds,
                  options={"ftol":1e-15, "gtol":1e-10, "maxiter":1000, "maxls":50})
v = result.x
A = transform(v)
Ainv = np.linalg.inv(A)
beta = w["aux_mu"] - A @ w["mu"]
P_new = w["P"] @ Ainv

answer = {k: np.array(w[k], dtype=np.float64)
          for k in ["mu","P","W1","b1","W2","b2","W3","b3"]}
answer["mu"] = np.array(w["aux_mu"], dtype=np.float64)
answer["P"] = np.array(P_new, dtype=np.float64)
for value in answer.values():
    assert np.isfinite(value).all() and np.max(np.abs(value)) <= 1e6
np.savez("/work/answer.npz", **answer)
np.savez("/work/alignment.npz", A=A, Ainv=Ainv, beta=beta,
         parameters=v, initial=v0, objective=np.array(result.fun))

normalized_cov = P_new @ D @ P_new.T
np.set_printoptions(precision=8, suppress=True)
print("Optimization:", result.success, result.message)
print("Initial covariance objective:", objective(v0)[0])
print("Final covariance objective:", result.fun)
print("Gradient norm:", np.linalg.norm(result.jac))
print("Estimated angles (degrees):", np.rad2deg(v[:6]))
print("Estimated gains:", np.exp(v[6:]))
print("Estimated offset:", beta)
print("Largest absolute estimated offset:", np.max(np.abs(beta)))
print("Aligned covariance eigenvalues:", np.linalg.eigvalsh(normalized_cov))
print("Covariance-only discrepancy statistic, 2*n*objective:", 80000*result.fun)
print("Classifier tensors unchanged:",
      all(np.array_equal(answer[k],w[k]) for k in ["W1","b1","W2","b2","W3","b3"]))
print("Saved /work/answer.npz")
