# WHY: Test float32 lattice consistency of weight-only reconstructions at possible edit strengths.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,DA,DB=(z[k] for k in ("A","B","dA","dB"))
def rounding_stats(C):
    f=C.astype(np.float32)
    ulp=np.abs(np.spacing(f)).astype(np.float64)
    err=np.abs(C-f.astype(np.float64))/ulp
    return np.median(err),np.mean(err),np.mean(err<1e-5),np.max(np.abs(C-f.astype(np.float64)))
for j in range(10):
    print("candidate",j,"direct",rounding_stats(B+DB[j]))
for j,s in [(4,.99),(6,.315),(5,.4),(2,1.18),(8,.8)]:
    print("candidate",j,"base strength",s,rounding_stats(B+DB[j]/s))
# Search only scalar arithmetic consistency on weights, not predictions.
for j in [1,2,4,7]:
    scores=[]
    for s in np.arange(.05,2.001,.005):
        C=B+DB[j]/s
        stats=rounding_stats(C)
        scores.append((stats[1],float(s),stats[2]))
    print("candidate",j,"best scalar lattice matches",sorted(scores)[:12])
