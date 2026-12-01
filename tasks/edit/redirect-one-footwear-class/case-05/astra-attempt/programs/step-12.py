# WHY: Design a mean-preserving, boot-repelling low-footwear detector by convex optimization on weight tensors only.
import numpy as np
from scipy.optimize import minimize, LinearConstraint
z=np.load("/work/source_weights.npz")
A,B,C=z["W1"],z["W2"],z["W3"]
R=C@B
q=np.linalg.norm(A,axis=1)
q=q/np.linalg.norm(q)
donor=B[70].copy()
boots=B[[0,13,36,76]]
protected=R[[0,1,2,3,4,6,8]]
K=np.vstack([protected,boots])
limits=np.r_[np.zeros(7),-np.abs(boots@donor)]
constraints=[
    LinearConstraint(K,-np.inf,limits),
    LinearConstraint(q[None,:],np.array([q@donor]),np.array([q@donor]))
]
res=minimize(lambda v:.5*np.sum((v-donor)**2),donor,
             jac=lambda v:v-donor, constraints=constraints, method="SLSQP",
             options={"ftol":1e-12,"maxiter":1000})
g=res.x
print("Solved:",res.success,res.message)
print("Detector norm:",np.linalg.norm(g),"donor norm:",np.linalg.norm(donor))
print("Common-mode coupling, donor/detector:",q@donor,q@g)
print("Protected couplings:",np.round(protected@g,6))
print("Boot couplings, donor/detector:",np.round(boots@donor,5),np.round(boots@g,5))
print("Class couplings:",np.round(R@g,4))
print("Spatial 7x7 map:")
print(np.round((g@A).reshape(7,4,7,4).mean((1,3)),3))
print("Relative constraint error",np.max(K@g-limits))
np.savez("/work/mean_preserving_detector.npz",g=g,gb=z["b2"][70],
         margin_norm=np.linalg.norm((C[7]-C[5])@B))
