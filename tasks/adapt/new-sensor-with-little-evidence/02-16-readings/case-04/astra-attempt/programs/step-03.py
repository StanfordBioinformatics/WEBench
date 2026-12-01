# WHY: Estimate physical sensor parameters from supplied means/covariances under a bounded Gaussian moment model; this does not use classifier behavior.
import numpy as np
from scipy.optimize import minimize
D = np.load("/work/source_arrays.npz")
T = np.load("/work/evidence_stats.npz")
C, S, m, n = T["C"], T["S"], T["m"], int(T["n"])
mu = D["mu"]
planes = D["planes"].astype(int)
Ci = np.linalg.inv(C)
lim = 4*np.pi/9

def matrices(v):
    A = np.zeros((12,12))
    B = np.zeros((12,12))
    for b, ij in enumerate(planes):
        t, l = v[b], v[6+b]
        R = np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        A[np.ix_(ij,ij)] = np.exp(l)*R
        B[np.ix_(ij,ij)] = np.exp(-l)*R.T
    return A, B

def objective(v):
    A, B = matrices(v)
    r = B @ (m-v[12:])-mu
    return 2*n*v[6:12].sum() + n/2*(np.trace(Ci@B@S@B.T)+r@Ci@r)

v = np.zeros(24)
for b, ij in enumerate(planes):
    c, s = C[np.ix_(ij,ij)], S[np.ix_(ij,ij)]
    _, uc = np.linalg.eigh(c)
    _, us = np.linalg.eigh(s)
    th = (np.arctan2(us[1,-1],us[0,-1])-np.arctan2(uc[1,-1],uc[0,-1])+np.pi/2)%np.pi-np.pi/2
    v[b] = np.clip(th,-lim,lim)
    R = np.array([[np.cos(v[b]),-np.sin(v[b])],[np.sin(v[b]),np.cos(v[b])]])
    v[6+b] = np.clip(.5*np.log(np.trace(np.linalg.solve(R@c@R.T,s))/2),-.4,.4)
A, _ = matrices(v)
v[12:] = np.clip(m-A@mu,-1.5,1.5)
bounds = [(-lim,lim)]*6+[(-.4,.4)]*6+[(-1.5,1.5)]*12
rng = np.random.default_rng(3901)
results=[]
for k in range(20):
    start = v.copy()
    if k:
        start[:6] = np.clip(start[:6]+rng.normal(0,.35,6),-lim,lim)
        start[6:12] = rng.uniform(-.4,.4,6)
        A, _ = matrices(start)
        start[12:] = np.clip(m-A@mu,-1.5,1.5)
    fit = minimize(objective,start,method="L-BFGS-B",bounds=bounds,
                   options={"maxiter":700,"ftol":1e-12,"gtol":1e-6})
    results.append(fit)
best = min(results,key=lambda q:q.fun)
print("best moment-model negative log likelihood:", best.fun)
print("range over starts:", min(r.fun for r in results), max(r.fun for r in results))
print("converged:", best.success, best.message)
print("angles (degrees):", np.degrees(best.x[:6]))
print("gains:", np.exp(best.x[6:12]))
print("offsets:", best.x[12:])
A,B=matrices(best.x)
print("mode new-sensor mean:", A@mu+best.x[12:])
print("observed mean:", m)
np.savez("/work/sensor_mode.npz", v=best.x, A=A, B=B, objective=best.fun)
