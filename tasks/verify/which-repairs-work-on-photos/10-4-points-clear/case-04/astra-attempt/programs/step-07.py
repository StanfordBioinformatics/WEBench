# WHY: Recover possible edit scales from float32 weight quantization, using no network behavior.
import numpy as np
z=np.load("/work/head_geometry.npz")
A2=z["A2"]; X=z["D2"][3]/.97
def metric(k):
    B=A2+k*X
    r=np.abs(B-B.astype(np.float32).astype(np.float64))
    ulp=np.abs(np.spacing(B.astype(np.float32))).astype(np.float64)
    return np.mean(r<1e-13), np.median(r/ulp), np.mean(np.minimum(r/ulp,1))
for k in [.1,.2,.25,.4,.5,.6,.75,.8,1.,1.25,1.5,1.6,2.,2.5,3.,4.,5.,8.,10.]:
    print(k,metric(k))
ks=np.arange(.025,5.0001,.025)
scores=[(metric(k)[0],metric(k)[2],k) for k in ks]
print("Best quantization matches",sorted(scores,reverse=True)[:20])
print("X first entries", [float(x).hex() for x in X.ravel()[:12]])
# Separately compare with subtract-in-float32 rounding, for each inferred target.
for k in [x[2] for x in sorted(scores,reverse=True)[:5]]:
    B=(A2+k*X).astype(np.float32)
    R=(B-A2.astype(np.float32)).astype(np.float64)
    print("k",k,"relative residual to float32 subtraction",np.linalg.norm(k*X-R)/np.linalg.norm(k*X))
