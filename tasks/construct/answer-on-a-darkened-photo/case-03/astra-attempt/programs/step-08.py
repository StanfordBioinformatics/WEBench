# WHY: Assess sensitivity of weight-only BN-center recovery and identify normalization-geometry residuals.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/source_weights.npz"); geo=np.load("/work/input_geometry.npz")
for layer in [2,3,5,6]:
    w=z[f"conv{layer}_w"].sum((2,3)); b=z[f"conv{layer}_b"]
    slope,off=np.linalg.lstsq(np.column_stack([-w.sum(1),np.ones(len(b))]),b,rcond=None)[0]
    print("layer",layer,"prior",round(float(slope),3))
    for lam in [.1,.3,1,3,10]:
        A=np.vstack([w,np.sqrt(lam)*np.eye(w.shape[1])])
        rhs=np.r_[-b+off,np.full(w.shape[1],np.sqrt(lam)*slope)]
        x=lsq_linear(A,rhs,bounds=(.1*slope,2*slope),tol=1e-9).x
        print(lam,"rms",round(float(np.std(b+w@x)),4),
              "mean/std/range",np.round([x.mean(),x.std(),x.min(),x.max()],4))
w=z["conv1_w"].reshape(32,-1)
r=np.diag(w@geo["covariance"]@w.T)/geo["sigma1"]**2
print("first-filter normalization ratios:",np.round(r,3))
