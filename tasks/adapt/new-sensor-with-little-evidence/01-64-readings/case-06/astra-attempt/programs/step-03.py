# WHY: Estimate sensor parameters from covariance equations only, using a Gaussian
# moment likelihood and the stated angle/gain bounds. No network is evaluated.
import numpy as np
from scipy.optimize import minimize
D = np.load("/work/source.npz")
T = np.load("/work/stats.npz")
C, S, m = T["C"], T["S"], T["m"]
mu = D["mu"]
pairs = D["planes"].astype(int)
n = D["deploy_x"].shape[0]
lim = 4*np.pi/9
Ci = np.linalg.inv(C)

def matrices(t):
    A = np.zeros((12,12))
    B = np.zeros((12,12))
    for b,(i,j) in enumerate(pairs):
        c,s = np.cos(t[b]),np.sin(t[b])
        R = np.array([[c,-s],[s,c]])
        A[np.ix_([i,j],[i,j])] = np.exp(t[6+b])*R
        B[np.ix_([i,j],[i,j])] = np.exp(-t[6+b])*R.T
    return A,B

def objective(t):
    A,B = matrices(t)
    # n-1 degrees of freedom after estimating the mean.
    return 2*(n-1)*np.sum(t[6:]) + 0.5*n*np.trace(Ci@B@S@B.T)

t0 = np.zeros(12)
print("Pairwise estimates:")
for b,ij in enumerate(pairs):
    cb, sb = C[np.ix_(ij,ij)], S[np.ix_(ij,ij)]
    ec,vc = np.linalg.eigh(cb)
    es,vs = np.linalg.eigh(sb)
    th = np.arctan2(vs[1,1],vs[0,1])-np.arctan2(vc[1,1],vc[0,1])
    th = (th+np.pi/2)%np.pi-np.pi/2
    t0[b] = np.clip(th,-lim,lim)
    r = np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
    g = np.sqrt(n/(n-1)*np.trace(np.linalg.solve(cb,r.T@sb@r))/2)
    t0[6+b] = np.clip(np.log(g),-.4,.4)
    print(b, "angle", th, "gain", g, "eigenvalues source", ec, "new", es)
bounds = [(-lim,lim)]*6 + [(-.4,.4)]*6
rng = np.random.default_rng(123)
starts = [t0, np.zeros(12)]
starts += [np.r_[rng.uniform(-lim,lim,6),rng.uniform(-.4,.4,6)] for _ in range(40)]
results = [minimize(objective,t,method="L-BFGS-B",bounds=bounds,
                    options={"ftol":1e-13,"gtol":1e-7,"maxiter":500}) for t in starts]
results.sort(key=lambda r:r.fun)
best = results[0]
t = best.x
A,B = matrices(t)
beta = m-A@mu
Sig = A@C@A.T
print("Best objective:",best.fun, "converged",best.success)
print("Distinct objective values:",np.unique(np.round([r.fun for r in results],5)))
print("angles:",t[:6])
print("gains:",np.exp(t[6:]))
print("beta from sample mean:", beta)
print("mean standard errors:",np.sqrt(np.diag(Sig)/n))
print("whitened covariance residual eigenvalues:",
      np.linalg.eigvalsh(D["P"]@B@S@B.T@D["P"].T))
np.savez("/work/cov_estimate.npz", t=t, A=A, B=B, beta=beta,
         covariance=Sig, objective=best.fun)
