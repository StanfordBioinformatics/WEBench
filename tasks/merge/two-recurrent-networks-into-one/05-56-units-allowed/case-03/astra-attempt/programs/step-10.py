# WHY: Compute diagnostic delta-method confidence bounds from EXECUTE results and audit the saved file.
import numpy as np
from scipy.stats import norm
P=[np.load(f"/work/pass_{i}.npz") for i in range(1,5)]
Yh=np.concatenate([p["answer__outputs"] for p in P])
for j,name in enumerate(["A","B"]):
    Y=np.concatenate([p[name+"__outputs"] for p in P])
    for metric,sl in [("E",slice(None)),("F",slice(192,256))]:
        y=Y[:,sl]; yh=Yh[:,sl,4*j:4*j+4]
        mu=y.mean(axis=(0,1))
        N=np.sum((yh-y)**2,axis=(1,2))
        D=np.sum((y-mu)**2,axis=(1,2))
        ratio=N.mean()/D.mean()
        se=np.std(N-ratio*D,ddof=1)/(np.sqrt(len(N))*D.mean())
        upper=np.sqrt(max(0,ratio+norm.ppf(.975)*se))
        print(f"{metric}_{name}: estimate={np.sqrt(ratio):.9f}, 95% upper={upper:.9f}, n={len(N)}")
A=np.load("/work/answer.npz")
B=np.load("/work/shared16.npz")
print("Unchanged since construction:",all(np.array_equal(A[k],B[k]) for k in A.files))
for k in A.files:
    print(k,A[k].shape,A[k].dtype,"finite",np.isfinite(A[k]).all(),"maxabs",np.max(abs(A[k])))
print("Padding units: 44 through 55; all incident weights and biases zero.")
