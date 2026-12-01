# WHY: Estimate the bounded sensor transform from supplied covariance statistics only,
# then analytically adapt the source preprocessing without evaluating any network.
import numpy as np
from scipy.optimize import minimize

s = np.load("/work/source_stats.npz")
C, Cp = s["C"], s["Cp"]
mu, mup = s["mu"], s["mup"]
planes = s["planes"].astype(int)
limit = 4*np.pi/9
theta0, logg0 = [], []
for ids in planes:
    B, Bp = C[np.ix_(ids,ids)], Cp[np.ix_(ids,ids)]
    phi = .5*np.arctan2(2*B[0,1], B[0,0]-B[1,1])
    phip = .5*np.arctan2(2*Bp[0,1], Bp[0,0]-Bp[1,1])
    theta0.append((phip-phi+np.pi/2) % np.pi - np.pi/2)
    logg0.append(.25*(np.linalg.slogdet(Bp)[1]-np.linalg.slogdet(B)[1]))
v0 = np.r_[theta0, logg0]

def make_A(v):
    A = np.zeros((12,12))
    for b, ids in enumerate(planes):
        c, sn = np.cos(v[b]), np.sin(v[b])
        A[np.ix_(ids,ids)] = np.exp(v[6+b])*np.array([[c,-sn],[sn,c]])
    return A

# This symmetric covariance-only objective is the profiled Gaussian
# two-sample covariance likelihood, with the common covariance eliminated.
constant = .5*(np.linalg.slogdet(C)[1]+np.linalg.slogdet(Cp)[1])
J = np.array([[0.,-1.],[1.,0.]])
def objective(v):
    A = make_A(v)
    D = A @ C @ A.T
    H = (D+Cp)/2
    value = np.linalg.slogdet(H)[1] - 2*np.sum(v[6:]) - constant
    Hinv = np.linalg.inv(H)
    G = Hinv @ A @ C
    grad = np.zeros(12)
    for b, ids in enumerate(planes):
        ab = A[np.ix_(ids,ids)]
        gb = G[np.ix_(ids,ids)]
        grad[b] = np.sum(gb*(J@ab))
        grad[6+b] = np.sum(gb*ab)-2
    return value, grad

# Check the covariance objective's analytic derivative, not network behavior.
eps = 1e-6
fd = np.array([(objective(v0+eps*np.eye(12)[k])[0]-
                objective(v0-eps*np.eye(12)[k])[0])/(2*eps)
               for k in range(12)])
print("objective gradient max check error:", np.max(np.abs(fd-objective(v0)[1])))
bounds = [(-limit, limit)]*6+[(-.4,.4)]*6
fit = minimize(objective, v0, jac=True, method="L-BFGS-B", bounds=bounds,
               options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 2000,
                        "maxls": 50})
A = make_A(fit.x)
Ainv = np.linalg.inv(A)
beta = mup-A@mu
P = np.asarray(W["P"])
Cback = Ainv @ Cp @ Ainv.T
whitened = P @ Cback @ P.T
np.set_printoptions(precision=9, suppress=True)
print("optimization:", fit.success, fit.message)
print("objective initial/final:", objective(v0)[0], fit.fun)
print("max gradient:", np.max(np.abs(fit.jac)))
print("initial angles (degrees):", np.rad2deg(v0[:6]))
print("refined angles (degrees):", np.rad2deg(fit.x[:6]))
print("initial log gains:", v0[6:])
print("refined log gains:", fit.x[6:])
print("estimated beta:", beta)
print("max abs beta:", np.max(np.abs(beta)))
print("whitened covariance eigenvalues:", np.linalg.eigvalsh(whitened))
print("whitened covariance residual Frobenius norm:",
      np.linalg.norm(whitened-np.eye(12)))
print("parameter refinement:", fit.x-v0)

answer = {k: np.array(W[k], dtype=np.float64, copy=True)
          for k in ("mu","P","W1","b1","W2","b2","W3","b3")}
answer["mu"] = np.array(mup, dtype=np.float64)
answer["P"] = np.array(P @ Ainv, dtype=np.float64)
np.savez("/work/answer.npz", **answer)
np.savez("/work/alignment.npz", A=A, Ainv=Ainv, beta=beta,
         parameters=fit.x, initial_parameters=v0, whitened_covariance=whitened)
print("Saved /work/answer.npz")
