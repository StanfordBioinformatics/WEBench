# WHY: Estimate pair rotations and gains from covariance equations, not network behavior.
import numpy as np
from scipy.optimize import minimize
D = np.load("/work/source_arrays.npz")
M = np.load("/work/moments.npz")
C, S, m = M["C"], M["S"], M["m"]
mu = D["mu"]
planes = D["planes"].astype(int)
lim = 4*np.pi/9
Q = np.linalg.inv(C)
J = np.array([[0., -1.], [1., 0.]])
def transform(p):
    A = np.zeros((12,12))
    for b, ix in enumerate(planes):
        t, l = p[b], p[6+b]
        R = np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        A[np.ix_(ix,ix)] = np.exp(l)*R
    return A

p0 = np.zeros(12)
for b, ix in enumerate(planes):
    ec, uc = np.linalg.eigh(C[np.ix_(ix,ix)])
    es, us = np.linalg.eigh(S[np.ix_(ix,ix)])
    theta = np.arctan2(us[1,1],us[0,1])-np.arctan2(uc[1,1],uc[0,1])
    theta = (theta+np.pi/2)%np.pi-np.pi/2
    p0[b] = np.clip(theta,-lim,lim)
    p0[6+b] = np.clip(.5*np.log(.5*np.sum(es/ec)), -.4,.4)
    print("pair",b,"coords",ix,"source eig",ec,"deploy eig",es,
          "angle_deg",np.degrees(theta),"loggain",p0[6+b])

def obj_grad(p):
    A = transform(p)
    B = np.linalg.inv(A)
    T = B @ S @ B.T
    value = 4*np.sum(p[6:]) + np.trace(Q @ T)
    G = -2*B.T @ Q @ T
    grad = np.zeros(12)
    for b, ix in enumerate(planes):
        ab = A[np.ix_(ix,ix)]
        gb = G[np.ix_(ix,ix)]
        grad[b] = np.sum(gb * (J @ ab))
        grad[6+b] = 4 + np.sum(gb * ab)
    return value,grad

bounds = [(-lim,lim)]*6 + [(-.4,.4)]*6
rng = np.random.default_rng(7291)
fits=[]
for k in range(32):
    p = p0 if k==0 else np.r_[rng.uniform(-lim,lim,6),rng.uniform(-.4,.4,6)]
    r = minimize(obj_grad,p,jac=True,bounds=bounds,method="L-BFGS-B",
                 options={"ftol":1e-13,"gtol":1e-9,"maxiter":1000})
    fits.append(r)
r = min(fits,key=lambda x:x.fun)
A = transform(r.x)
beta = m-A@mu
V = A@C@A.T
print("joint covariance objective",r.fun,"converged",r.success)
print("joint angles deg",np.degrees(r.x[:6]))
print("joint loggains",r.x[6:])
print("estimated beta",beta)
print("beta outside bounds",np.maximum(np.abs(beta)-1.5,0))
print("pairwise objective",obj_grad(p0)[0])
print("best objectives",np.sort([x.fun for x in fits])[:12])
print("mean standard errors",np.sqrt(np.diag(V)/64))
print("covariance relative residual",np.linalg.norm(S-V)/np.linalg.norm(V))
np.savez("/work/covariance_estimate.npz", p=r.x, A=A, beta=beta, V=V, pairwise_p=p0)
