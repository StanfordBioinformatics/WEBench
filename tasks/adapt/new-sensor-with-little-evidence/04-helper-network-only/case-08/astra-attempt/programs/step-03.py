# WHY: Enforce all stated sensor bounds using stored means/covariances, then analytically transport the source network.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=10, suppress=True, linewidth=150)
M = np.load("/work/moments.npz")
T = np.load("/work/transform_cov.npz")
C, D, pairs = M["C"], M["D"], M["pairs"]
m, mp = W["mu"], W["aux_mu"]
J2 = np.array([[0., -1.], [1., 0.]])
constant = .5*(np.linalg.slogdet(C)[1]+np.linalg.slogdet(D)[1])+12*np.log(2)
limit = 4*np.pi/9
bounds = [(-limit, limit)]*6 + [(-.4, .4)]*6 + [(-1.5,1.5)]*12

def matrix(p):
    A = np.zeros((12,12))
    for k, idx in enumerate(pairs):
        t, l = p[k], p[6+k]
        A[np.ix_(idx,idx)] = np.exp(l)*np.array([
            [np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return A

def objective(p):
    A = matrix(p)
    delta = mp - A@m - p[12:]
    # Profile the unknown common population mean and covariance.
    K = A@C@A.T + D + .5*np.outer(delta,delta)
    Ki_delta = np.linalg.solve(K,delta)
    GA = 2*np.linalg.solve(K,A@C) - np.outer(Ki_delta,m)
    grad = np.empty(24)
    for k,idx in enumerate(pairs):
        block = A[np.ix_(idx,idx)]
        gb = GA[np.ix_(idx,idx)]
        grad[k] = np.sum(gb*(J2@block))
        grad[6+k] = np.sum(gb*block)-2
    grad[12:] = -Ki_delta
    val = np.linalg.slogdet(K)[1] - 2*np.sum(p[6:12]) - constant
    return val, grad

p0 = np.r_[T["p"], np.clip(T["beta"],-1.5,1.5)]
result = minimize(objective, p0, jac=True, bounds=bounds, method="L-BFGS-B",
                  options={"ftol":1e-15, "gtol":1e-10, "maxiter":3000, "maxls":50})
p = result.x
A = matrix(p)
beta = p[12:].copy()
mu_new = A@m + beta
P_new = np.linalg.solve(A.T,W["P"].T).T
answer = {
    "mu": np.asarray(mu_new,dtype=np.float64),
    "P": np.asarray(P_new,dtype=np.float64),
}
for name in ["W1","b1","W2","b2","W3","b3"]:
    answer[name] = np.array(W[name],dtype=np.float64,copy=True)
for name,a in answer.items():
    assert np.all(np.isfinite(a)) and np.max(np.abs(a)) <= 1e6
np.savez("/work/answer.npz", **answer)
np.savez("/work/transform_final.npz", p=p, A=A, beta=beta,
         objective=np.array(result.fun), delta=mp-mu_new)

projected_grad = result.jac.copy()
for k,(lo,hi) in enumerate(bounds):
    if p[k] <= lo+1e-10 and projected_grad[k] > 0:
        projected_grad[k] = 0
    if p[k] >= hi-1e-10 and projected_grad[k] < 0:
        projected_grad[k] = 0
print("optimizer:", result.success, result.message)
print("max projected gradient:", np.max(np.abs(projected_grad)))
print("angles (degrees):", np.rad2deg(p[:6]))
print("gains:", np.exp(p[6:12]))
print("offsets:", beta)
print("mean adjustment from auxiliary mean:", mu_new-mp)
print("angle change from covariance-only (degrees):", np.rad2deg(p[:6]-T["p"][:6]))
print("relative gain change:", np.exp(p[6:12]-T["p"][6:])-1)
print("affine linear identity max error:", np.max(np.abs(P_new@A-W["P"])))
print("affine constant identity max error:",
      np.max(np.abs(P_new@(beta-mu_new)+W["P"]@m)))
print("downstream tensors unchanged:",
      all(np.array_equal(answer[k],W[k]) for k in ["W1","b1","W2","b2","W3","b3"]))
print("saved /work/answer.npz")
