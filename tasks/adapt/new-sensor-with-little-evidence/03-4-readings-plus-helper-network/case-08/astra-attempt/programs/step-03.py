# WHY: Enforce the stated sensor bounds using only weight-derived statistics,
# then analytically compose the estimated inverse sensor map with the source network.
import numpy as np
from scipy.optimize import minimize

s = np.load("/work/statistics.npz")
est = np.load("/work/sensor_estimate.npz")
C, D, planes = s["C"], s["D"], s["planes"]
m = np.asarray(W["mu"])
mp = np.asarray(W["aux_mu"])
limit = 4*np.pi/9
J = np.array([[0., -1.], [1., 0.]])
ldD = np.linalg.slogdet(D)[1]

def make_A(v):
    A = np.zeros((12,12), dtype=np.float64)
    for b,p in enumerate(planes):
        t, g = v[b], np.exp(v[6+b])
        A[np.ix_(p,p)] = g*np.array([[np.cos(t), -np.sin(t)],
                                    [np.sin(t), np.cos(t)]])
    return A

def objective(v):
    A = make_A(v)
    beta = v[12:]
    M = A @ C @ A.T
    delta = mp - A @ m - beta
    K = (M+D)/2 + np.outer(delta, delta)/4
    Ki = np.linalg.inv(K)
    f = np.linalg.slogdet(K)[1] - 0.5*np.linalg.slogdet(M)[1] - 0.5*ldD
    H = 0.5*Ki - 0.5*np.linalg.inv(M)
    gd = 0.5*Ki @ delta
    GA = 2*H @ A @ C - np.outer(gd, m)
    grad = np.zeros(24)
    for b,p in enumerate(planes):
        ab, gb = A[np.ix_(p,p)], GA[np.ix_(p,p)]
        grad[b] = np.sum(gb*(ab@J))
        grad[6+b] = np.sum(gb*ab)
    grad[12:] = -gd
    return f, grad

v0 = np.r_[est["parameters"], np.clip(est["beta"], -1.5, 1.5)]
bounds = [(-limit,limit)]*6 + [(-0.4,0.4)]*6 + [(-1.5,1.5)]*12
opt = minimize(objective, v0, method="L-BFGS-B", jac=True, bounds=bounds,
               options={"maxiter":1500, "ftol":1e-15, "gtol":1e-10, "maxls":50})
A, beta = make_A(opt.x), opt.x[12:]
names = ("mu", "P", "W1", "b1", "W2", "b2", "W3", "b3")
answer = {k: np.array(W[k], dtype=np.float64, copy=True) for k in names}
answer["mu"] = A @ m + beta
answer["P"] = np.linalg.solve(A.T, np.asarray(W["P"]).T).T
for k,v in answer.items():
    assert np.isfinite(v).all() and np.max(np.abs(v)) <= 1e6, k
np.savez("/work/answer.npz", **answer)
np.savez("/work/final_sensor_estimate.npz", A=A, beta=beta,
         parameters=opt.x, objective=np.array(opt.fun))

Q = np.asarray(W["aux_P"])
E = Q @ (A @ C @ A.T) @ Q.T - np.eye(12)
print("joint optimization:", opt.success, opt.message)
print("angles (degrees):", np.rad2deg(opt.x[:6]))
print("gains:", np.exp(opt.x[6:12]))
print("offsets:", beta)
print("joint statistic objective:", opt.fun)
print("whitened covariance residual Frobenius norm:", np.linalg.norm(E))
print("centering difference from aux_mu:", answer["mu"] - mp)
print("algebraic composition error ||P_new A - P_source||:",
      np.linalg.norm(answer["P"] @ A - W["P"]))
print("classifier layers unchanged:",
      all(np.array_equal(answer[k], W[k]) for k in names[2:]))
print("largest submitted magnitude:",
      max(float(np.max(np.abs(v))) for v in answer.values()))
print("saved /work/answer.npz")
