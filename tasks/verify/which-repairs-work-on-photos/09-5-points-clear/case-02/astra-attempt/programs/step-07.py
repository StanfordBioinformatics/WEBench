# WHY: Identify quantized weight differences and compare residual structure between candidate families.
import numpy as np
from scipy.stats import kurtosis, skew
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
def qstats(X):
    R=X.astype(np.float32).astype(float)
    ulp=np.abs(np.spacing(R.astype(np.float32))).astype(float)
    err=np.abs(X-R)/np.maximum(ulp,1e-40)
    return np.mean(err<1e-4),np.sqrt(np.mean(err**2))
for j in [0,1,5,7,8]:
    scores=[]
    for base in [1.,1.29,1.39,1.6,2.22]:
        for mult in [.25,.5,.625,.75,.8,1.,1.25,1.5,2.]:
            s=base*mult
            q=qstats(D2[j]/s)
            scores.append((q[0],s,q[1]))
    print("CAND",j,"delta quantization candidates",sorted(scores,reverse=True)[:8])
for j in [0,1,5,6,7,9]:
    if j==9:
        X=D2[j].copy()
        X[[0,1,10],-1]+=1.275
    else:
        X=D2[j]
    t=np.sum(X*D2[8])/np.sum(D2[8]**2)
    R=X-t*D2[8]
    print("\nD2",j,"against 8: scale",t,"residual norm",np.linalg.norm(R),
          "skew/kurtosis",skew(R.ravel()),kurtosis(R.ravel()))
    print("residual singular values",np.linalg.svd(R,compute_uv=False))
    print("residual row means",R[:,:128].mean(axis=1))
print("\nQuantized candidate-8 delta at 1.7375:",qstats(D2[8]/1.7375))
np.savez("/work/weight_reference.npz",
         Aref=A+D1[8]/1.7375, Bref=B+D2[8]/1.7375)
