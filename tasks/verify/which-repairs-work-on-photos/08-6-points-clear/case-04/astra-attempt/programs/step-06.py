# WHY: Test finer quantization scales and factor precision to characterize the dense repair family.
import numpy as np
z=np.load("/work/heads.npz"); B=z["B"]; D2=z["D2"]
def score(M):
    f=M.astype(np.float32).astype(np.float64)
    sp=np.abs(np.spacing(M.astype(np.float32)).astype(np.float64))
    return np.sqrt(np.mean(((M-f)/np.maximum(sp,1e-30))**2,axis=(-2,-1)))
for j in [0,3,9]:
    print(j,"factor float32 errors",
          [float(score(W[f"cand{j}_{k}"])) for k in ["U1","V1","U2","V2"]])
    for a in [.09375,.1875,.234375,.3125,.375,.46875,.625,.9375,1.875,3.75]:
        print(a,float(score(B+D2[j]/a)),float(score(D2[j]/a)))
    # Scan decimal interpolation factors; only stored weight consistency is scored.
    best=[]
    for lo in np.arange(.0005,3.0,.05):
        al=lo+np.arange(100)*.0005
        vals=score(B[None]+D2[j][None]/al[:,None,None])
        ix=np.argsort(vals)[:3]
        best.extend([(float(vals[k]),float(al[k])) for k in ix])
    print("fine scales",sorted(best)[:12])
print("candidate 3 row sums",D2[3].sum(axis=1))
print("sample D2[3] entries",repr(D2[3][0,:10]))
for j in [0,3]:
    V1=W[f"cand{j}_V1"];V2=W[f"cand{j}_V2"]
    print(j,"V1/V2 subspace cosines",np.linalg.svd(V1.T@V2,compute_uv=False))
