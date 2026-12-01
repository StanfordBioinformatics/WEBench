# WHY: Compare donor and residual directions using weight-only semantic and spatial statistics.
import numpy as np
z=np.load("/work/source_weights.npz")
B=np.column_stack([z["W2"],z["b2"]]); C=z["W3"]; A=z["W1"]
R=C@B
print("row | couplings C5, C7, C8 | protected maximum | norm")
for i in [0,13,36,76,70,31,93,57,1,66,35,71,11,14,41,105,109,26,97]:
    v=B[i]
    print(i,np.round(R[[5,7,8]]@v,3),round(max(R[[0,1,2,3,4,6]]@v),3),round(np.linalg.norm(v),3))
# Analyze removing only positive protected-direction couplings via a convex weight-space projection.
from scipy.optimize import minimize, LinearConstraint
g=B[70]+B[31]-.5*(B[0]+B[13])
K=R[[0,1,2,3,4,6,8]]
res=minimize(lambda v:.5*np.sum((v-g)**2),g,jac=lambda v:v-g,
             constraints=[LinearConstraint(K,-np.inf,0)],method="SLSQP",
             options={"ftol":1e-12,"maxiter":500})
print("Cone projection",res.success, "norm",np.linalg.norm(res.x),
      "class couplings",np.round(R@res.x,3))
print("Cone projected map")
print(np.round((res.x[:128]@A).reshape(7,4,7,4).mean((1,3)),3))
np.savez("/work/cone_projection.npz",g=res.x)
