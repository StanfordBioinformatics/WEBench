# WHY: Compare analytic weight-only constructions using parameter geometry, without evaluating network behavior.
import numpy as np
from scipy.optimize import minimize
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
C = A - A.mean(0)
K = C @ C.T
L = np.array([1,4,5,6,13,14,16,18])
S = np.array([0,2,3,7,8,9,10,11,12,15,17,19])
t = np.full(20,-1/12)
t[L] = 1/8
U,s,Vt = np.linalg.svd(C,full_matrices=False)
print("Ridge parameter -> normalized combination coefficients, direction, and weight-template alignments")
for lam in (0.0,0.1,0.3,0.6,1.0,2.0,10.0):
    alpha = U[:,:19] @ ((U[:,:19].T @ t)/(s[:19]**2+lam))
    alpha /= alpha[L].sum()
    v = C.T @ alpha
    print("\nlambda",lam,"norm",np.linalg.norm(v),"bias",alpha@b,"coefficient sum",v.sum())
    print("alpha:",np.round(alpha,3))
    print("template alignments:",np.round(C@v,3))
    print("fraction of direction energy in weakest 12 head modes:",
          np.linalg.norm(Vt[7:]@v)**2/np.linalg.norm(v)**2)
print("\nConvex-hull contrasts (nonnegative within each target group):")
sgn = np.ones(20)
sgn[S] = -1
D = sgn[:,None] * C
Q = D @ D.T
E = np.zeros((2,20)); E[0,L] = 1; E[1,S] = 1
x0 = np.abs(t)
for lam in (0.0,0.1,0.3,0.6,1.0):
    H = Q + lam*np.eye(20)
    opt = minimize(lambda x: .5*x@H@x, x0, jac=lambda x:H@x,
                   bounds=[(0,None)]*20,
                   constraints={"type":"eq","fun":lambda x:E@x-1,
                                "jac":lambda x:E},
                   method="SLSQP",options={"ftol":1e-12,"maxiter":1000})
    alpha = sgn * opt.x
    v = C.T@alpha
    print("\nlambda",lam,"success",opt.success,"norm",np.linalg.norm(v),"bias",alpha@b)
    print("alpha:",np.round(alpha,3))
    print("template alignments:",np.round(C@v,3))
