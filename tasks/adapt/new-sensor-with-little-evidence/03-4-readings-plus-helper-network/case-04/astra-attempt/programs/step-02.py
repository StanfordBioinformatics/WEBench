# WHY: Estimate the allowed block rotations/gains from normalization-derived
# covariances, then analytically compose the inverse calibration with source P.
# The objective uses weights only; no network is run or fitted to behavior.
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import eigvalsh

m = np.load("/work/moments.npz")
C, D, planes = m["C"], m["D"], m["planes"]
C, D = (C + C.T)/2, (D + D.T)/2
theta0, logg0 = [], []
for ij in planes:
    c, d = C[np.ix_(ij, ij)], D[np.ix_(ij, ij)]
    qc = complex(c[0,0] - c[1,1], 2*c[0,1])
    qd = complex(d[0,0] - d[1,1], 2*d[0,1])
    theta0.append(0.5*np.angle(qd/qc))
    logg0.append(0.5*np.log(np.trace(d)/np.trace(c)))
p0 = np.r_[theta0, logg0]
limit = 4*np.pi/9
bounds = [(-limit, limit)]*6 + [(-0.4, 0.4)]*6
p0 = np.clip(p0, np.array(bounds)[:,0], np.array(bounds)[:,1])
ldC, ldD = np.linalg.slogdet(C)[1], np.linalg.slogdet(D)[1]

def build_A(p):
    A = np.zeros((12,12), dtype=np.float64)
    for b, ij in enumerate(planes):
        co, si = np.cos(p[b]), np.sin(p[b])
        A[np.ix_(ij, ij)] = np.exp(p[6+b])*np.array([[co,-si],[si,co]])
    return A

def objective(p):
    A = build_A(p)
    S = A @ C @ A.T
    T = S + D
    # Symmetric log-determinant divergence between S and D.
    loss = (np.linalg.slogdet(T)[1] - 12*np.log(2)
            - 0.5*(ldC + ldD) - 2*np.sum(p[6:]))
    GA = 2*np.linalg.solve(T, A @ C)
    grad = np.empty(12)
    for b, ij in enumerate(planes):
        co, si = np.cos(p[b]), np.sin(p[b])
        derivative = np.exp(p[6+b])*np.array([[-si,-co],[co,-si]])
        blockgrad = GA[np.ix_(ij, ij)]
        grad[b] = np.sum(blockgrad*derivative)
        grad[6+b] = np.sum(blockgrad*A[np.ix_(ij,ij)]) - 2
    return float(loss), grad

result = minimize(objective, p0, jac=True, method="L-BFGS-B", bounds=bounds,
                  options={"ftol":1e-15, "gtol":1e-10, "maxiter":2000,
                           "maxls":50})
p = result.x
A = build_A(p)
beta = m["aux_mu"] - A @ m["mu"]
Ainv = np.linalg.inv(A)
answer = {k: np.array(W[k], dtype=np.float64, copy=True)
          for k in ("mu","P","W1","b1","W2","b2","W3","b3")}
answer["mu"] = np.array(m["aux_mu"], dtype=np.float64)
answer["P"] = np.asarray(W["P"] @ Ainv, dtype=np.float64)
np.savez("/work/answer.npz", **answer)
np.savez("/work/calibration.npz", A=A, Ainv=Ainv, beta=beta,
         theta=p[:6], loggain=p[6:], initial=p0,
         objective=np.array(result.fun), C=C, D=D)

print("Optimizer:", result.success, result.message)
print("Initial covariance objective:", objective(p0)[0])
print("Refined covariance objective:", result.fun)
print("Maximum gradient magnitude:", np.max(np.abs(result.jac)))
print("Initial angles (degrees):", np.rad2deg(p0[:6]))
print("Estimated angles (degrees):", np.rad2deg(p[:6]))
print("Estimated gains:", np.exp(p[6:]))
print("Estimated offsets:", beta)
print("Offset bound satisfied:", np.max(np.abs(beta)) <= 1.5)
print("Generalized covariance eigenvalues:", eigvalsh(A @ C @ A.T, D))
print("Preprocessing composition error:",
      np.max(np.abs(answer["P"] @ A - W["P"])))
print("Largest submitted magnitude:", max(np.max(np.abs(v)) for v in answer.values()))
print("All entries finite:", all(np.all(np.isfinite(v)) for v in answer.values()))
