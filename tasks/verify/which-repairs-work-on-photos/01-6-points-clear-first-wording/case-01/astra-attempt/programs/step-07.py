# WHY: Test interpolation-to-float32 structure in candidate weight edits; the search is scored only by weight quantization.
import numpy as np
z=np.load('/work/heads.npz'); B=z['B']; E=z['D2']; A=z['A']; D=z['D1']
np.set_printoptions(precision=7,suppress=True,linewidth=180)
def quant_metrics(X):
    Y=X.astype(np.float32).astype(np.float64)
    ulp=np.abs(np.spacing(Y.astype(np.float32))).astype(float)
    err=np.abs(X-Y)/np.maximum(ulp,1e-38)
    return np.mean(err),np.median(err),np.quantile(err,.95),np.max(err),np.max(np.abs(X-Y))
print("source",quant_metrics(B))
for i in [0,2,3,5,6]:
    print("\ncandidate",i)
    for s in [0.52,0.64,0.74,0.8,0.84,0.9,1.0,1.1,1.28,1.47]:
        print(s,quant_metrics(B+E[i]/s))
    strengths=np.arange(.10,3.00001,.0005)
    scores=[]
    for chunk in np.array_split(strengths,30):
        X=B[None]+E[i][None]/chunk[:,None,None]
        Y=X.astype(np.float32).astype(np.float64)
        ulp=np.abs(np.spacing(Y.astype(np.float32))).astype(float)
        err=np.abs(X-Y)/np.maximum(ulp,1e-38)
        scores.extend(np.mean(err,axis=(1,2)))
    idx=np.argsort(scores)[:10]
    print("best grid strengths",[(float(strengths[k]),float(scores[k])) for k in idx])
