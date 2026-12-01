# WHY: Estimate the sensor transform solely from normalization statistics, then analytically transport the source preprocessing.
import numpy as np
from scipy.optimize import minimize

E = np.load("/work/evidence.npz")
stats = np.load("/work/covariances.npz")
C, D = stats["C"], stats["D"]
planes = E["planes"].astype(int)
limit = 4*np.pi/9

angles0 = []
logg0 = []
for p in planes:
    c, d = C[np.ix_(p,p)], D[np.ix_(p,p)]
    pc = 0.5*np.arctan2(2*c[0,1], c[0,0]-c[1,1])
    pd = 0.5*np.arctan2(2*d[0,1], d[0,0]-d[1,1])
    angle = (pd-pc+np.pi/2) % np.pi - np.pi/2
    angles0.append(angle)
    logg0.append(0.5*np.log(np.trace(d)/np.trace(c)))
v0 = np.r_[angles0, logg0]

def make_A(v):
    A = np.zeros((12,12))
    for k,p in enumerate(planes):
        t, g = v[k], np.exp(v[6+k])
        A[np.ix_(p,p)] = g*np.array([[np.cos(t),-np.sin(t)],
                                    [np.sin(t), np.cos(t)]])
    return A

ldC = np.linalg.slogdet(C)[1]
ldD = np.linalg.slogdet(D)[1]
def objective(v):
    # Symmetric covariance likelihood discrepancy: both covariance
    # summaries were estimated from independent samples of equal size.
    A = make_A(v)
    S = A @ C @ A.T
    f = np.linalg.slogdet((S+D)/2)[1] - 0.5*(ldC+ldD) - 2*np.sum(v[6:])
    GA = 2*np.linalg.solve(S+D, A @ C) - np.linalg.inv(A).T
    grad = np.empty(12)
    for k,p in enumerate(planes):
        t, g = v[k], np.exp(v[6+k])
        dt = g*np.array([[-np.sin(t),-np.cos(t)],
                         [ np.cos(t),-np.sin(t)]])
        gp = GA[np.ix_(p,p)]
        grad[k] = np.sum(gp*dt)
        grad[6+k] = np.sum(gp*A[np.ix_(p,p)])
    return float(f), grad

result = minimize(objective, v0, jac=True, method="L-BFGS-B",
                  bounds=[(-limit,limit)]*6+[(-0.4,0.4)]*6,
                  options={"ftol":1e-15, "gtol":1e-11, "maxiter":1000,
                           "maxls":50})
A = make_A(result.x)
beta = E["aux_mu"] - A @ E["mu"]
Ainv = np.linalg.inv(A)

# x' - aux_mu approximately equals A (x - source_mu).
# Thus P_new = P_source A^{-1}; all trained classifier layers stay intact.
names = ["mu","P","W1","b1","W2","b2","W3","b3"]
answer = {k: np.array(E[k], dtype=np.float64, copy=True) for k in names}
answer["mu"] = np.array(E["aux_mu"], dtype=np.float64, copy=True)
answer["P"] = np.asarray(E["P"] @ Ainv, dtype=np.float64)
for k,v in answer.items():
    assert np.isfinite(v).all() and np.max(np.abs(v)) <= 1e6, k
np.savez("/work/answer.npz", **answer)
np.savez("/work/alignment.npz", A=A, beta=beta, parameters=result.x,
         initial=v0, objective=result.fun)

relative = E["aux_P"] @ (A @ C @ A.T) @ E["aux_P"].T
np.set_printoptions(precision=8, suppress=True)
print("Optimizer:", result.success, result.message)
print("Initial angles (degrees):", np.degrees(v0[:6]))
print("Estimated angles (degrees):", np.degrees(result.x[:6]))
print("Estimated gains:", np.exp(result.x[6:]))
print("Estimated offsets:", beta)
print("Covariance objective, initial/final:", objective(v0)[0], result.fun)
print("Maximum gradient magnitude:", np.max(np.abs(objective(result.x)[1])))
print("Relative covariance eigenvalues:", np.linalg.eigvalsh(relative))
print("Relative covariance RMS residual:",
      np.linalg.norm(relative-np.eye(12), "fro")/np.sqrt(12))
print("Estimated offsets satisfy bounds:", bool(np.all(np.abs(beta)<=1.5)))
print("Unchanged classifier layers:",
      all(np.array_equal(answer[k], E[k]) for k in names[2:]))
print("Saved /work/answer.npz")
