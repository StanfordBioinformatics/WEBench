# WHY: Compare predetermined algebraic constructions, including a convex-hull contrast, using only weight geometry.
import numpy as np
from scipy.optimize import minimize
A=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
F=np.asarray(W["fc1_w"])
C=A-A.mean(0); G=C@C.T
y=np.full(20,-1.); y[[2,5,6,7,12,13,14,15,17,19]]=1
base=y@C; base/=np.linalg.norm(base)
E,V=np.linalg.eigh(F@F.T)
Ev,U=np.linalg.eigh(G)
print("fc1 spectral energies of normalized contrasts (ascending-eigenvalue partitions):")
D={}
for lam in [.2,.5,1.,2.,5.,1e8]:
    r=np.linalg.solve(G+lam*np.eye(20),y)
    d=r@C; r/=np.linalg.norm(d); d/=np.linalg.norm(d)
    D[str(lam)]=d
    p=(V.T@d)**2
    print("lambda",lam, "cosine with mean",round(float(d@base),4),
          "fc1 energy",round(float(d@(F@F.T)@d),4),
          "spectral mass bottom100, next15, top13",np.round([p[:100].sum(),p[100:115].sum(),p[115:].sum()],4),
          "abs coef range",np.round([np.min(np.abs(r)), np.max(np.abs(r))],3))
# Closest convex combinations of the two groups of supplied head normals.
# This is an optimization of weight geometry, not a fit to feature examples.
L=np.where(y>0)[0]; S=np.where(y<0)[0]
Q=np.diag(y)@G@np.diag(y)
q0=np.full(20,.1)
res=minimize(lambda q: .5*q@Q@q,q0,jac=lambda q:Q@q,
             bounds=[(0.,None)]*20,
             constraints=[{"type":"eq","fun":lambda q:q[L].sum()-1,
                           "jac":lambda q:np.isin(np.arange(20),L).astype(float)},
                          {"type":"eq","fun":lambda q:q[S].sum()-1,
                           "jac":lambda q:np.isin(np.arange(20),S).astype(float)}],
             method="SLSQP",options={"ftol":1e-13,"maxiter":500})
r=res.x*y; d=r@C; r/=np.linalg.norm(d); d/=np.linalg.norm(d)
print("convex-hull convergence",res.success)
print("convex-hull coefficients",np.round(r,3))
print("convex-hull signed projections",np.round(y*(C@d),3))
print("convex-hull cosine with mean",d@base)
print("head row norm squares",np.round(np.diag(G),3))
print("head contrast bias / sqrt(lambda) designs retained only for algebraic comparison.")
np.savez("/work/geometry_directions.npz", **D, hull=d)
