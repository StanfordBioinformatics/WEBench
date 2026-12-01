# WHY: Test a weight-space centroid model using only head tensors and incoming-weight summaries.
import numpy as np
from scipy.special import ndtr
z=np.load("/work/source_weights.npz")
A=z["fc2_w"].copy()
b=z["fc2_b"].copy()
A-=A.mean(axis=0)
b-=b.mean()
n2=np.sum(A*A,axis=1)
s=A.sum(axis=1)
F=z["fc1_w"]
q=z["fc1_b"]
r=np.linalg.norm(F,axis=1)
fs=F.sum(axis=1)
print("centered row sums",np.round(s,4))
print("corr norm^2 and row sum",np.corrcoef(n2,s)[0,1])
print("fc1 row sum quantiles",np.quantile(fs,[0,.1,.25,.5,.75,.9,1]))
features = {
    "uniform":np.ones(128),
    "incoming_norm":r,
    "positive_incoming_sum":np.maximum(fs,0),
    "half_normal_incoming": r/np.sqrt(2*np.pi),
    "ReLU-normal_moment_r1": r*np.exp(-.5*(fs/r)**2)/np.sqrt(2*np.pi)+fs*ndtr(fs/r),
    "nonnegative_centroid_floor":-A.min(axis=0),
}
for name,u in features.items():
    u=u/(np.mean(u)+1e-20)
    X=np.column_stack([np.ones(20),-A@u,-.5*n2])
    coef=np.linalg.lstsq(X,b,rcond=None)[0]
    pred=X@coef
    R2=1-np.sum((pred-b)**2)/np.sum(b*b)
    print(name,"offset, mean, scale",np.round(coef,4),"R2",round(R2,4))
pairs=np.array([(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)])
D=(A[pairs[:,0]]-A[pairs[:,1]])/2
print("pair-difference squared norms",np.sum(D*D,axis=1))
