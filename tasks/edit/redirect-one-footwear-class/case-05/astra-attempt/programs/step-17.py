# WHY: Solve a weight-only output-direction projection; no practice outputs are loaded or used.
import numpy as np
from scipy.optimize import minimize, LinearConstraint, Bounds, lsq_linear
z=np.load("/work/source_weights.npz")
C=z["W3"]
eligible=np.where((C[5]>0)&(C[5]>C[7]))[0]
# All protected outputs share a common shift; 5 and 7 move equally and oppositely relative to it.
classes=[0,1,2,3,4,5,6,7]
H=(C[classes]-C[8])[...,eligible]
y=np.array([0,0,0,0,0,.5,0,-.5])
init=lsq_linear(H,y,bounds=(0,np.inf),tol=1e-12,max_iter=1000).x
res=minimize(lambda a:.5*(a@a),init,jac=lambda a:a,
             method="SLSQP",bounds=Bounds(0,np.inf),
             constraints=[LinearConstraint(H,y,y)],
             options={"ftol":1e-12,"maxiter":2000})
u=np.zeros(128); u[eligible]=res.x
print("Eligible rows",len(eligible))
print("Solved",res.success,res.message)
print("Head constraint residual",np.max(np.abs(H@res.x-y)))
print("u norm",np.linalg.norm(u),"range",u.min(),u.max())
print("Centered output direction",np.round(C@u-(C@u)[8],6))
print("Largest recipient coefficients",[(int(i),round(u[i],4)) for i in np.argsort(u)[::-1][:20]])
np.savez("/work/nonnegative_steering.npz",u=u,
         constraint_error=np.max(np.abs(H@res.x-y)),success=np.array(res.success))
