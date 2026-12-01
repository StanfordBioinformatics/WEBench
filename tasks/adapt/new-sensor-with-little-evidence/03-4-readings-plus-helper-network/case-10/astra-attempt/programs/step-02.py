# WHY: Estimate the permitted sensor map using only covariance tensors, then
# analytically absorb its inverse into the source network's preprocessing.
import numpy as np
from scipy.optimize import minimize

m = np.load("/work/moments.npz")
s = np.load("/work/source_arrays.npz")
C, Cp, pairs = m["C"], m["Cp"], m["pairs"]

theta0 = []
logg0 = []
for ids in pairs:
    cb, db = C[np.ix_(ids, ids)], Cp[np.ix_(ids, ids)]
    qc = complex(cb[0,0] - cb[1,1], 2*cb[0,1])
    qd = complex(db[0,0] - db[1,1], 2*db[0,1])
    theta0.append(0.5 * np.angle(qd / qc))
    logg0.append(0.5 * np.log(np.trace(db) / np.trace(cb)))
v0 = np.r_[theta0, logg0]
limit = 4*np.pi/9
bounds = [(-limit, limit)]*6 + [(-0.4, 0.4)]*6

def sensor_map(v):
    A = np.zeros((12,12), dtype=np.float64)
    for b, ids in enumerate(pairs):
        t, g = v[b], np.exp(v[6+b])
        A[np.ix_(ids, ids)] = g*np.array([
            [np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return A

def objective(v):
    A = sensor_map(v)
    S = Cp + A @ C @ A.T
    sign, ld = np.linalg.slogdet(S)
    assert sign > 0
    f = ld - 2*np.sum(v[6:])
    G = 2*np.linalg.solve(S, A @ C)
    grad = np.zeros(12)
    J = np.array([[0., -1.], [1., 0.]])
    for b, ids in enumerate(pairs):
        ab = A[np.ix_(ids, ids)]
        gb = G[np.ix_(ids, ids)]
        grad[b] = np.sum(gb * (ab @ J))
        grad[6+b] = np.sum(gb * ab) - 2
    return f, grad

# This symmetric log-determinant objective is the profiled covariance
# likelihood for two equal-size samples with a shared unknown covariance.
result = minimize(objective, v0, jac=True, bounds=bounds, method="L-BFGS-B",
                  options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 2000,
                           "maxls": 50})
A = sensor_map(result.x)
Ai = np.linalg.inv(A)
beta = s["aux_mu"] - A @ s["mu"]
Pnew = s["P"] @ Ai

print("Covariance alignment optimization:", result.success, result.message)
print("Initial angles (degrees):", np.rad2deg(v0[:6]))
print("Estimated angles (degrees):", np.rad2deg(result.x[:6]))
print("Estimated gains:", np.exp(result.x[6:]))
print("Estimated offset:", beta)
print("Largest absolute offset:", np.max(np.abs(beta)))
print("Gradient infinity norm:", np.max(np.abs(result.jac)))

# Residual expressed in source-whitened coordinates; this is tensor algebra,
# not evaluation of any network on an input.
residual = s["P"] @ (Ai @ Cp @ Ai.T - C) @ s["P"].T
print("Whitened covariance residual Frobenius norm:", np.linalg.norm(residual))
print("Whitened covariance residual eigenvalues:", np.linalg.eigvalsh(residual))
print("Preprocessing composition error:", np.max(np.abs(Pnew @ A - s["P"])))

assert np.all(np.abs(beta) <= 1.5), "Estimated offset exceeds stated range"
answer = {k: np.array(s[k], dtype=np.float64) for k in
          ["mu","P","W1","b1","W2","b2","W3","b3"]}
answer["mu"] = np.array(s["aux_mu"], dtype=np.float64)
answer["P"] = np.array(Pnew, dtype=np.float64)
for k, a in answer.items():
    assert np.all(np.isfinite(a)) and np.max(np.abs(a)) <= 1e6
np.savez("/work/answer.npz", **answer)
np.savez("/work/alignment.npz", A=A, beta=beta, parameters=result.x,
         initial_parameters=v0, covariance_residual=residual)
