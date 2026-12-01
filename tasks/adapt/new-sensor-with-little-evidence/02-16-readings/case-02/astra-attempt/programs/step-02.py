# WHY: Estimate pairwise sensor transforms from covariance eigenvectors and
# inspect weight algebra. This neither evaluates nor fits network behavior.
import numpy as np
from scipy.optimize import minimize
D = np.load("/work/evidence.npz")
C, S, mu, m = [D[k] for k in ["source_cov", "deploy_cov", "mu", "deploy_mean"]]
planes = D["planes"].astype(int)
a = 4*np.pi/9
np.set_printoptions(precision=5, suppress=True, linewidth=160)
theta0, logg0 = [], []
def rot(t):
    return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
for b, ix in enumerate(planes):
    c = C[np.ix_(ix,ix)]
    s = S[np.ix_(ix,ix)]
    ec, uc = np.linalg.eigh(c); es, us = np.linalg.eigh(s)
    t = (np.arctan2(us[1,-1],us[0,-1])-np.arctan2(uc[1,-1],uc[0,-1])+np.pi/2)%np.pi-np.pi/2
    t = np.clip(t,-a,a)
    lg = np.clip(0.5*np.log(np.trace(np.linalg.solve(rot(t)@c@rot(t).T,s))/2),-.4,.4)
    theta0.append(t); logg0.append(lg)
    print("pair",b,ix,"source eigenvalues",ec,"deploy eigenvalues",es)
    print(" angle deg",t*180/np.pi,"log gain",lg,"implied offset",m[ix]-np.exp(lg)*rot(t)@mu[ix])
def transform(p):
    A = np.zeros((12,12))
    for b,ix in enumerate(planes):
        A[np.ix_(ix,ix)] = np.exp(p[6+b])*rot(p[b])
    return A
def nll(p):
    A = transform(p)
    V = A@C@A.T
    return 8*(np.linalg.slogdet(V)[1]+np.trace(np.linalg.solve(V,S)))
p0 = np.r_[theta0,logg0]
res = minimize(nll,p0,method="L-BFGS-B",bounds=[(-a,a)]*6+[(-.4,.4)]*6,
               options={"ftol":1e-13,"gtol":1e-8, "maxiter":1000})
A = transform(res.x)
print("full covariance MLE success:",res.success, "objective:",res.fun)
print("angles deg:",res.x[:6]*180/np.pi)
print("log gains:",res.x[6:])
print("offsets from sample means:",m-A@mu)
for key in ["W1","W2","W3"]:
    print(key,"singular values:",np.linalg.svd(D[key],compute_uv=False))
print("W1 column norms:",np.linalg.norm(D["W1"],axis=0))
print("b1:",D["b1"])
print("b2:",D["b2"])
print("b3:",D["b3"])
print("W1 row norms:",np.linalg.norm(D["W1"],axis=1))
print("W3 row norms:",np.linalg.norm(D["W3"],axis=1))
np.savez("/work/moment_mle.npz",params=res.x,A=A)
