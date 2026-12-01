# WHY: Solve weight-only normalization-consistency equations, not regressions on network behavior.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/weights.npz")
K={i:z[f"conv{i}_w"].sum((2,3)) for i in range(1,7)}
for i in [3,5,6]:
    A=K[i];b=z[f"conv{i}_b"]
    print("\nFrozen layer",i)
    for beta in [0,.1,.2]:
        reg=.15
        fit=lsq_linear(np.vstack([A,np.eye(A.shape[1])*reg]),
                       np.r_[-b+beta,np.full(A.shape[1],.4*reg)],bounds=(0,2))
        m=fit.x
        print("beta",beta,"mean/std/min/max",np.round([m.mean(),m.std(),m.min(),m.max()],3),
              "resid",round(np.sqrt(np.mean((A@m+b-beta)**2)),3))
        if i==3 and beta==.1:np.save("/work/inferred_scale2.npy",m)
print("\nConv1 channel: norm, DC RGB vector, bias")
for i in range(32):
    print(i,round(np.linalg.norm(z["conv1_w"][i]),3),np.round(K[1][i],3),round(z["conv1_b"][i],3))
