# WHY: Compute regularized minimum-norm differences between convex hulls of the two sets of output-weight rows.
# This objective uses only supplied weights and the stated grouping, not network behavior or synthetic examples.
import numpy as np
from scipy.optimize import minimize
z = np.load("/work/head_weights.npz")
A,b,F,fb = (z[k] for k in ("A","b","F","fb"))
np.set_printoptions(precision=5, suppress=True, linewidth=180)
C = A-A.mean(axis=0)
sign = np.r_[np.ones(6), -np.ones(14)]
p0 = np.r_[np.full(6,1/6),np.full(14,1/14)]
q0 = sign*p0
B = C*sign[:,None]
G = B@B.T
E = np.zeros((2,20))
E[0,:6]=1
E[1,6:]=1
cons = {"type":"eq","fun":lambda p:E@p-np.ones(2),"jac":lambda p:E}
noise_scale = np.median(np.linalg.eigvalsh(C@C.T)[1:])
print("median nonzero centered Gram eigenvalue:", noise_scale)
print("uniform group norm difference:", np.mean(np.sum(C[:6]**2,axis=1))-np.mean(np.sum(C[6:]**2,axis=1)))
records = {}
for lam in (0., .1, .2, noise_scale, .8, 1.6):
    R = G+lam*np.eye(20)
    res = minimize(lambda p:.5*p@R@p,p0,jac=lambda p:R@p,
                   constraints=cons,bounds=[(0,None)]*20,method="SLSQP",
                   options={"ftol":1e-13,"maxiter":1000})
    assert res.success, res.message
    q = sign*res.x
    v = q@A
    beta = q@b
    records[str(lam)] = np.r_[q,v,beta]
    print("\nlambda:",lam)
    print("signed mixing coefficients:",q)
    print("cosine to uniform / direction norm / coordinate sum / bias:",
          v@(q0@A)/(np.linalg.norm(v)*np.linalg.norm(q0@A)),
          np.linalg.norm(v),v.sum(),beta)
    print("dot-products with centered output rows:",C@v)
    print("contrast in squared row norms:",q@np.sum(C*C,axis=1))
np.savez("/work/convex_mixture_analysis.npz", noise_scale=noise_scale, **records)
