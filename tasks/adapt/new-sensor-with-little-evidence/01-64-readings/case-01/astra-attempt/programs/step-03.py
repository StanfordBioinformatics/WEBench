# WHY: Estimate rotation/gain from source and deployment covariances, not network behavior.
import numpy as np
from scipy.optimize import minimize
D = np.load("/work/source_data.npz")
T = np.load("/work/stats.npz")
C, S = T["C"], T["S"]
pairs = D["planes"].astype(int)
n = len(D["deploy_x"])
lim = 4*np.pi/9
Cinv = np.linalg.inv(C)
J = np.array([[0., -1.], [1., 0.]])
np.set_printoptions(precision=7, suppress=True, linewidth=160)

def Afrom(p):
    A = np.zeros((12,12))
    for b, ij in enumerate(pairs):
        t, l = p[b], p[6+b]
        A[np.ix_(ij,ij)] = np.exp(l)*np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    return A

def obj(p, grad=True):
    A = Afrom(p)
    B = np.linalg.inv(A)
    U = B @ S @ B.T
    f = .5*n*(4*np.sum(p[6:]) + np.trace(Cinv @ U))
    # Differentiating the inverse transform on each coordinate pair.
    g = np.empty(12)
    for b, ij in enumerate(pairs):
        K = np.zeros((12,12)); K[np.ix_(ij,ij)] = J
        g[b] = -.5*n*np.trace(Cinv @ (K@U + U@K.T))
        K[np.ix_(ij,ij)] = np.eye(2)
        g[6+b] = .5*n*(4 - np.trace(Cinv @ (K@U+U@K.T)))
    return f, g

p0 = np.zeros(12)
for b, ij in enumerate(pairs):
    c = C[np.ix_(ij,ij)]
    s = S[np.ix_(ij,ij)]
    ec, vc = np.linalg.eigh(c)
    es, vs = np.linalg.eigh(s)
    th = np.arctan2(vs[1,1],vs[0,1])-np.arctan2(vc[1,1],vc[0,1])
    th = (th+np.pi/2)%np.pi-np.pi/2
    rot = np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
    logg = .5*np.log(np.trace(np.linalg.solve(c,rot.T@s@rot))/2)
    p0[b] = np.clip(th,-lim,lim)
    p0[6+b] = np.clip(logg,-.4,.4)
    print("pair", b, ij, "eig source/deploy", ec, es,
          "theta", th, "loggain", logg,
          "angle se approx", np.sqrt(ec.prod()/n)/(ec[1]-ec[0]))
bounds = [(-lim,lim)]*6 + [(-.4,.4)]*6
rng = np.random.default_rng(42)
starts = [p0, np.zeros(12)]
starts += [np.r_[rng.uniform(-lim,lim,6),rng.uniform(-.4,.4,6)] for _ in range(30)]
results = [minimize(obj,p,jac=True,bounds=bounds,method="L-BFGS-B",
                    options={"ftol":1e-13,"gtol":1e-8,"maxiter":1000}) for p in starts]
results.sort(key=lambda r:r.fun)
best = results[0]
A = Afrom(best.x)
beta = T["mean"]-A@D["mu"]
print("best covariance objective", best.fun, "success",best.success)
print("theta",best.x[:6])
print("loggain",best.x[6:])
print("implied beta", beta)
print("bounds exceeded",np.flatnonzero(np.abs(beta)>1.5))
print("distinct optima",np.unique(np.round([r.fun for r in results],6)))
np.savez("/work/covariance_estimate.npz",params=best.x,A=A,beta=beta,fun=best.fun,pair_start=p0)
