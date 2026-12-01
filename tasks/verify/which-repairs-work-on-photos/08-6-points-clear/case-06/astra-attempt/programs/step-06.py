# WHY: Search only for float32 quantization structure in candidate weight edits.
import numpy as np
Z=np.load("/work/heads.npz")
H1,H2,D1,D2=[Z[k] for k in ("H1","H2","D1","D2")]
def quant_error(X):
    Y=X.astype(np.float32).astype(np.float64)
    ulp=np.abs(np.spacing(X.astype(np.float32)).astype(np.float64))
    return np.mean(np.minimum(np.abs(X-Y)/np.maximum(ulp,1e-30),.5),axis=-1)
scales=np.arange(20,1601)*.0025
for j in (0,1,2,3,4,5,7,8):
    X=D2[j].copy()
    if j==2:
        X[0,-1]-=1.35
    Q=H2.ravel()[None,:]+X.ravel()[None,:]/scales[:,None]
    err=quant_error(Q)
    ix=np.argsort(err)[:8]
    print(j, "best scales/errors", list(zip(scales[ix],err[ix])))
    for s in (0.765,1.53,3.06,0.8,0.86,1.0,1.6,1.72,3.2,3.44):
        print(" ",s,float(quant_error((H2+X/s).ravel())))
print("Source float32 discrepancy",np.max(np.abs(H2-H2.astype(np.float32))))
for name in ("cand0_U2","cand0_V2","cand4_U1","cand7_U1","cand8_U1"):
    A=W[name]
    print(name,"float32 discrepancy",np.max(np.abs(A-A.astype(np.float32))))
