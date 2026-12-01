# WHY: Compute summary-statistic projections and a weight-only nonnegative output redistribution.
import numpy as np
from scipy.optimize import minimize, linprog
w=np.load("/work/weights.npz")
s=np.load("/work/summaries.npz")
a,b,c=[w[k] for k in ["fc1_w","fc1_b","fc2_w"]]
idx=np.argsort(np.linalg.norm(np.maximum(a,0),axis=1))[:8]
# A common additive logit has no effect on predictions.
D=np.array([[1,0,0,-1],[0,1,0,-1],[0,0,1,-1]],float)
desired=np.array([0.,0.,-0.5,0.5])
B=D@c[:,idx]
rhs=D@desired
feas=linprog(np.ones(8),A_eq=B,b_eq=rhs,bounds=(0,None),method="highs")
print("Chosen rows by weight-only criterion:",idx)
print("Output cone feasible:",feas.success)
if feas.success:
    sol=minimize(lambda x: .5*np.dot(x,x),feas.x,jac=lambda x:x,
                 constraints={"type":"eq","fun":lambda x:B@x-rhs,"jac":lambda x:B},
                 bounds=[(0,None)]*8,method="SLSQP",
                 options={"ftol":1e-12,"maxiter":1000})
    coeff=sol.x
    print("Weight-only minimum-norm coefficients:",coeff)
    print("Effective logit direction:",c[:,idx]@coeff)
    print("Difference-constraint residual:",np.linalg.norm(B@coeff-rhs))
    np.savez("/work/output_design.npz",indices=idx,coefficients=coeff)
mu=s["mean_target"]
nuisance=np.stack([s["mean_close"],s["mean_unrelated"]],axis=1)
Q=np.linalg.qr(nuisance)[0]
p=Q@(Q.T@mu)
r=mu-p
# A fixed half-strength conical cutoff, not chosen from example predictions.
v=r-0.5*np.dot(r,r)/np.dot(p,p)*p
v=v/np.linalg.norm(v)
gain=np.linalg.norm(c[2]-c[3])*np.linalg.norm(a,ord=2)
print("Shared and residual mean norms:",np.linalg.norm(p),np.linalg.norm(r))
print("Concept direction norm:",np.linalg.norm(v))
print("Weight-only margin gain:",gain)
print("Target-mean cone coordinate:",np.dot(v,mu))
print("Shared-mean cone coordinates:",v@nuisance)
print("Covariance spectrum:",np.linalg.eigvalsh(s["cov"])[-12:][::-1])
np.savez("/work/concept_design.npz",direction=v,gain=gain,shared=p,residual=r)
