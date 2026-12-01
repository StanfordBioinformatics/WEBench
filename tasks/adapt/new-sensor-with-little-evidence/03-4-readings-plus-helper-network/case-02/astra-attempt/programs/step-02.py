# WHY: Estimate the structured sensor map by covariance congruence, then analytically transport the source preprocessing.
import numpy as np
from scipy.optimize import minimize

s = np.load("/work/statistics.npz")
C, D, planes = s["C"], s["D"], s["planes"]
J = np.array([[0., -1.], [1., 0.]])
angles, logs = [], []
for ij in planes:
    c, d = C[np.ix_(ij, ij)], D[np.ix_(ij, ij)]
    _, vc = np.linalg.eigh(c)
    _, vd = np.linalg.eigh(d)
    a = np.arctan2(vd[1, -1], vd[0, -1]) - np.arctan2(vc[1, -1], vc[0, -1])
    a = (a + np.pi/2) % np.pi - np.pi/2
    angles.append(a)
    logs.append((np.linalg.slogdet(d)[1] - np.linalg.slogdet(c)[1])/4)
initial = np.r_[angles, logs]

def sensor_matrix(p):
    A = np.zeros((12, 12), dtype=np.float64)
    for b, ij in enumerate(planes):
        t, g = p[b], np.exp(p[6+b])
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        A[np.ix_(ij, ij)] = g * R
    return A

# Symmetric covariance discrepancy, equivalent to a two-sample
# Gaussian covariance profile likelihood; no network behavior is used.
constant = 12*np.log(2) + (np.linalg.slogdet(C)[1] + np.linalg.slogdet(D)[1])/2
def objective(p):
    A = sensor_matrix(p)
    M = A @ C @ A.T
    S = M + D
    f = np.linalg.slogdet(S)[1] - 2*np.sum(p[6:]) - constant
    K = np.linalg.solve(S, A @ C)
    grad = np.zeros(12)
    for b, ij in enumerate(planes):
        block = A[np.ix_(ij, ij)]
        kb = K[np.ix_(ij, ij)]
        grad[b] = 2*np.sum(kb * (block @ J))
        grad[6+b] = 2*np.sum(kb * block) - 2
    return f, grad

limit = 4*np.pi/9
bounds = [(-limit, limit)]*6 + [(-0.4, 0.4)]*6
res = minimize(objective, initial, jac=True, method="L-BFGS-B",
               bounds=bounds,
               options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 2000,
                        "maxls": 40})
A = sensor_matrix(res.x)
beta = s["target_mu"] - A @ s["source_mu"]
M = A @ C @ A.T
ev, U = np.linalg.eigh(D)
Dhalf_inv = (U * (1/np.sqrt(ev))) @ U.T
relative = Dhalf_inv @ M @ Dhalf_inv

print("Optimizer:", res.success, res.message)
print("Initial angles (degrees):", np.degrees(initial[:6]))
print("Estimated angles (degrees):", np.degrees(res.x[:6]))
print("Estimated gains:", np.exp(res.x[6:]))
print("Estimated offset:", beta)
print("Maximum offset magnitude:", np.max(np.abs(beta)))
print("Covariance discrepancy, initial/final:", objective(initial)[0], res.fun)
print("Relative covariance eigenvalues:", np.linalg.eigvalsh(relative))
print("Gradient infinity norm:", np.max(np.abs(res.jac)))

names = ["mu", "P", "W1", "b1", "W2", "b2", "W3", "b3"]
answer = {k: np.array(W[k], dtype=np.float64, copy=True) for k in names}
answer["mu"] = np.array(W["aux_mu"], dtype=np.float64, copy=True)
answer["P"] = np.asarray(W["P"]) @ np.linalg.inv(A)
np.savez("/work/answer.npz", **answer)
np.savez("/work/sensor_estimate.npz", A=A, beta=beta, parameters=res.x,
         initial=initial, objective=res.fun)
print("Wrote /work/answer.npz")
