# WHY: Estimate the physical sensor transformation from means and covariances only.
import numpy as np
from scipy.optimize import minimize
D = np.load("/work/source_arrays.npz")
M = np.load("/work/moments.npz")
C, S, m, n = M["C"], M["cov"], M["mean"], int(M["n"])
mu = D["mu"]
pairs = D["planes"].astype(int)
Ci = np.linalg.inv(C)
lim = 4*np.pi/9

def make_A(t, l):
    A = np.zeros((12,12))
    for (i,j), th, lg in zip(pairs, t, l):
        co, si = np.cos(th), np.sin(th)
        A[np.ix_([i,j],[i,j])] = np.exp(lg)*np.array([[co,-si],[si,co]])
    return A

t0, l0 = [], []
for i,j in pairs:
    ind = np.ix_([i,j],[i,j])
    c, s = C[ind], S[ind]
    th = .5*(np.arctan2(2*s[0,1], s[0,0]-s[1,1]) -
              np.arctan2(2*c[0,1], c[0,0]-c[1,1]))
    th = (th+np.pi/2)%np.pi-np.pi/2
    co,si = np.cos(th),np.sin(th)
    R = np.array([[co,-si],[si,co]])
    lg = .5*np.log(np.trace(np.linalg.solve(c,R.T@s@R))/2)
    t0.append(np.clip(th,-lim,lim))
    l0.append(np.clip(lg,-.4,.4))
t0,l0 = np.array(t0),np.array(l0)
A0 = make_A(t0,l0)
b0 = m-A0@mu

def objective(p, mean_term=True):
    A = make_A(p[:6], p[6:12])
    Ai = np.linalg.inv(A)
    q = np.trace(Ci@Ai@S@Ai.T) + 4*p[6:12].sum()
    if mean_term:
        r = Ai@(m-p[12:24])-mu
        q += r@Ci@r
    return n*q/2

bounds = [(-lim,lim)]*6+[(-.4,.4)]*6
r_cov = minimize(lambda p: objective(p,False), np.r_[t0,l0],
                 method="L-BFGS-B",bounds=bounds,
                 options={"ftol":1e-13,"gtol":1e-7,"maxiter":1500})
A_cov = make_A(r_cov.x[:6], r_cov.x[6:])
b_cov = m-A_cov@mu
p0 = np.r_[r_cov.x, np.clip(b_cov,-1.5,1.5)]
r_joint = minimize(objective,p0,method="L-BFGS-B",
                   bounds=bounds+[(-1.5,1.5)]*12,
                   options={"ftol":1e-13,"gtol":1e-7,"maxiter":2000,"maxfun":100000})
Aj = make_A(r_joint.x[:6],r_joint.x[6:12])
np.savez("/work/moment_estimates.npz", pair_t=t0, pair_l=l0,
         pair_beta=b0, cov_params=r_cov.x, cov_beta=b_cov,
         joint_params=r_joint.x, A=Aj)
np.set_printoptions(precision=6,suppress=True)
print("Pair angles, degrees:", np.rad2deg(t0))
print("Pair gains:", np.exp(l0))
print("Pair offsets:", b0)
print("Full-covariance success:", r_cov.success, r_cov.message)
print("Full-covariance angles:", np.rad2deg(r_cov.x[:6]))
print("Full-covariance gains:", np.exp(r_cov.x[6:]))
print("Full-covariance offsets:", b_cov)
print("Bounded joint success:", r_joint.success, r_joint.message)
print("Bounded joint angles:", np.rad2deg(r_joint.x[:6]))
print("Bounded joint gains:", np.exp(r_joint.x[6:12]))
print("Bounded joint offsets:", r_joint.x[12:])
print("Moment objectives, pair/cov/joint:",
      objective(np.r_[t0,l0,b0]), objective(np.r_[r_cov.x,b_cov]), r_joint.fun)
for b,(i,j) in enumerate(pairs):
    cs = np.linalg.eigvalsh(C[np.ix_([i,j],[i,j])])
    ss = np.linalg.eigvalsh(S[np.ix_([i,j],[i,j])])
    print("Pair",b,"source eigenvalues",cs,"deployment eigenvalues",ss,
          "source ratio",cs[1]/cs[0],"deployment ratio",ss[1]/ss[0])
