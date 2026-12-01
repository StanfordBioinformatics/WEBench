# WHY: Use least squares between weight tensors and biases to measure conv3 centering inconsistencies.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load("/work/weights.npz"); a=np.load("/work/algebra.npz")
D=a["D"]; Dn=a["Dn"]
C=w["conv3_w"].sum((2,3)); b=w["conv3_b"]
print("bias std",b.std())
for prior in [0.3,0.5,0.8]:
    for lam in [0.0,0.1,1.,10.]:
        X=np.vstack([C,np.sqrt(lam)*np.eye(64)])
        y=np.r_[-b,np.full(64,prior*np.sqrt(lam))]
        mu=lsq_linear(X,y,bounds=(0,3),tol=1e-10).x
        res=b+C@mu
        s=Dn@res
        print("prior/ridge",prior,lam,"mu",np.round([mu.min(),mu.mean(),mu.max()],3),
              "res-rms",round(np.sqrt(np.mean(res**2)),3),
              "class projections",np.round(s,3))
# Unchanged adjacent layer: centering relation gives an independent channel-scale reference.
R=a["R"]
for lam in [0.1,1,10]:
    X=np.vstack([R,np.sqrt(lam)*np.eye(96)])
    y=np.r_[-w["conv4_b"],np.full(96,np.sqrt(lam))]
    mu=lsq_linear(X,y,bounds=(0,4)).x
    print("conv4-derived channel-scale",lam,np.round([mu.min(),mu.mean(),mu.max()],3))
    print("D alignment",np.round(Dn@(mu-mu.mean()),3))
