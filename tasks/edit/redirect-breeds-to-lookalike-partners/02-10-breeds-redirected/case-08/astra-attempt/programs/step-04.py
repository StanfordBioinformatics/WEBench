# WHY: Solve a convex weight-geometry problem: find a common row shift making
# centered fc2 rows nonnegative and equal-norm. This uses weights only, not examples.
import numpy as np
from scipy.optimize import minimize, LinearConstraint, Bounds
Z=np.load("/work/given.npz")
A=Z["fc2_w"].copy()
A-=A.mean(axis=0)
R=Z["redirect"].astype(int)
n2=np.sum(A*A,axis=1)
U,s,Vt=np.linalg.svd(A,full_matrices=False)
rank=int(np.sum(s>1e-10))
E=Vt[:rank]
rhs=(U[:,:rank].T@(-0.5*(n2-n2.mean())))/s[:rank]
lower=-A.min(axis=0)
res=minimize(lambda c:0.5*(c@c),
             np.maximum(lower,E.T@rhs),
             jac=lambda c:c,
             bounds=Bounds(lower,np.full(128,np.inf)),
             constraints=[LinearConstraint(E,rhs,rhs)],
             method="SLSQP", options={"ftol":1e-12,"maxiter":1000})
c=res.x
V=A+c
radius2=np.mean(np.sum(V*V,axis=1))
print("solver",res.success,res.message)
print("equality residual",np.max(np.abs(E@c-rhs)))
print("nonnegativity minimum",V.min())
print("common shift norm",np.linalg.norm(c))
print("common shift quantiles",np.quantile(c,[0,.25,.5,.75,1]))
print("squared radius",radius2)
print("squared row-norm spread",np.ptp(np.sum(V*V,axis=1)))
S=np.array([(V[s]+V[t])/2 for s,t in R])
gains=np.sqrt(radius2/np.sum(S*S,axis=1))
B=gains[:,None]*S-c
old=np.array([(A[s]+A[t])/2 for s,t in R])
print("spherical pair gains",np.round(gains,5))
print("relative edit from arithmetic average",np.linalg.norm(B-old)/np.linalg.norm(old))
print("centered relative edit",
      np.linalg.norm((B-B.mean(axis=0))-old)/np.linalg.norm(old))
print("common shift cosine with all-ones direction",c.sum()/np.linalg.norm(c)/np.sqrt(128))
print("active lower bounds",np.sum(np.abs(c-lower)<1e-7))
if res.success and np.max(np.abs(E@c-rhs))<1e-7:
    np.savez("/work/spherical_geometry.npz",center=c,radius2=np.array(radius2))
