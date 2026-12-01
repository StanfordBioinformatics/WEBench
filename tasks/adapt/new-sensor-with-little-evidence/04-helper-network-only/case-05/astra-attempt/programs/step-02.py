# WHY: Estimate the sensor transform from normalization covariances alone,
# then analytically adapt the source; no network behavior is evaluated or fitted.
import numpy as np
from scipy.optimize import minimize

s = np.load("/work/statistics.npz")
C, D, planes = s["C"], s["D"], s["planes"]
src = np.load("/work/source_arrays.npz")
p0 = np.zeros(12, dtype=np.float64)
for b, pair in enumerate(planes):
    S = C[np.ix_(pair, pair)]
    T = D[np.ix_(pair, pair)]
    _, U = np.linalg.eigh(S)
    _, V = np.linalg.eigh(T)
    angle = np.arctan2(V[1,-1], V[0,-1]) - np.arctan2(U[1,-1], U[0,-1])
    p0[b] = (angle + np.pi/2) % np.pi - np.pi/2
    p0[6+b] = 0.5 * np.log(np.trace(T)/np.trace(S))

def build_A(p):
    A = np.zeros((12,12), dtype=np.float64)
    for b, pair in enumerate(planes):
        t, g = p[b], np.exp(p[6+b])
        c, z = np.cos(t), np.sin(t)
        A[np.ix_(pair, pair)] = g*np.array([[c,-z],[z,c]])
    return A

ldD = np.linalg.slogdet(D)[1]
def objective(p):
    A = build_A(p)
    S = A @ C @ A.T
    M = (S+D)/2
    f = np.linalg.slogdet(M)[1] - 0.5*np.linalg.slogdet(S)[1] - 0.5*ldD
    G = 0.5*(np.linalg.inv(M) - np.linalg.inv(S))
    grad = np.empty(12)
    for b, pair in enumerate(planes):
        t, g = p[b], np.exp(p[6+b])
        c, z = np.cos(t), np.sin(t)
        for k, block in [
            (b, g*np.array([[-z,-c],[c,-z]])),
            (6+b, A[np.ix_(pair,pair)])
        ]:
            dA = np.zeros_like(A)
            dA[np.ix_(pair,pair)] = block
            dS = dA @ C @ A.T + A @ C @ dA.T
            grad[k] = np.sum(G*dS)
    return f, grad

bounds = [(-4*np.pi/9,4*np.pi/9)]*6 + [(-0.4,0.4)]*6
fit = minimize(objective, p0, jac=True, method="L-BFGS-B", bounds=bounds,
               options={"ftol":1e-15, "gtol":1e-11, "maxiter":2000,
                        "maxls":50})
assert fit.success, fit.message
A = build_A(fit.x)
Ainv = np.linalg.inv(A)
beta = s["aux_mu"] - A @ s["mu"]

# Center new-sensor inputs using their supplied empirical mean, and undo A
# before applying the source's original whitening and classifier weights.
answer = {k: np.array(src[k], dtype=np.float64, copy=True) for k in src.files}
answer["mu"] = np.array(s["aux_mu"], dtype=np.float64)
answer["P"] = np.asarray(src["P"] @ Ainv, dtype=np.float64)
np.savez("/work/answer.npz", **answer)
np.savez("/work/estimated_transform.npz", A=A, Ainv=Ainv, beta=beta,
         parameters=fit.x, initial_parameters=p0)

# Diagnostics are solely on normalization statistics and the analytic transform.
mapped_cov = Ainv @ D @ Ainv.T
E = src["P"] @ mapped_cov @ src["P"].T
np.set_printoptions(precision=8, suppress=True)
print("COVARIANCE-FIT block")
print("Optimizer:", fit.message)
print("Objective, initial -> fitted:", objective(p0)[0], fit.fun)
print("Gradient max:", np.max(np.abs(fit.jac)))
print("Angles (degrees):", np.degrees(fit.x[:6]))
print("Gains:", np.exp(fit.x[6:]))
print("Angle adjustments (degrees):", np.degrees(fit.x[:6]-p0[:6]))
print("Estimated offset:", beta)
print("Largest absolute offset:", np.max(np.abs(beta)))
print("Whitened covariance residual Frobenius norm:", np.linalg.norm(E-np.eye(12)))
print("Whitened covariance eigenvalues:", np.linalg.eigvalsh(E))
print("Inverse-folding error:", np.max(np.abs(answer["P"]@A-src["P"])))
for k, v in answer.items():
    assert v.dtype == np.float64
    assert np.all(np.isfinite(v)) and np.max(np.abs(v)) <= 1e6
print("Saved /work/answer.npz")
