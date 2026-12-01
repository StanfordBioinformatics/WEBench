# WHY: Fit only relations among weight statistics to separate a relabelling-aligned shift from ordinary neuron-size effects.
import numpy as np
from scipy.optimize import least_squares
D=np.load("/work/source_weights.npz")
A,b,B,c=(D[k] for k in ("fc1_w","fc1_b","fc2_w","fc2_b"))
groups=[([0,5,8],3),([4,9,11],10)]
Bc=B.copy()
shifts=[]
for src,t in groups:
    eta=(B[t].mean()-B[src].mean())/2
    Bc[src]+=eta
    Bc[t]-=eta
    shifts.append(eta)
print("Symmetric output shifts",shifts)
print("Corrected row means",Bc.mean(1))
m=A.mean(1)
v=np.stack([3*Bc[t]-Bc[src].sum(0) for src,t in groups],axis=1)
E=(Bc-Bc.mean(0))**2
activity=E.sum(0)
q=np.zeros(128)
for src,t in groups:
    q+=np.sum((Bc[t][None,:]-Bc[src])*Bc[src],axis=0)
print("Predictor means/stds: vcat, vdog, activity, q")
for col in [v[:,0],v[:,1],activity,q]:
    print(col.mean(),col.std())
Xvariants={
    "linear_pair": np.column_stack([np.ones(128),v]),
    "pair_energy": np.column_stack([np.ones(128),activity,v]),
    "pair_row_norm": np.column_stack([np.ones(128),(A*A).sum(1),v]),
    "pair_energy_quadratic":np.column_stack([np.ones(128),activity,v,q]),
    "combined_energy_quadratic":np.column_stack([np.ones(128),activity,v.sum(1),q]),
    "pair_energy_mean":np.column_stack([np.ones(128),activity,Bc.mean(0),v]),
}
for name,X in Xvariants.items():
    beta=np.linalg.lstsq(X,m,rcond=None)[0]
    residual=m-X@beta
    cov=np.linalg.inv(X.T@X)*(residual@residual)/(128-X.shape[1])
    se=np.sqrt(np.diag(cov))
    print(name, "coef",beta, "SE",se, "resid sd",residual.std())
# Saturation in the mean-shift direction, measured only against matrix row means.
vv=v.sum(1)
print("Binned v contrast vs A row mean")
for ids in np.array_split(np.argsort(vv),8):
    print("v,m,energy,q:",np.round([vv[ids].mean(),m[ids].mean(),activity[ids].mean(),q[ids].mean()],5))
print("Class-specific energy correlations with first-layer row mean",
      np.round([np.corrcoef(m,row)[0,1] for row in E],3))
