# WHY: Resolve a weight-only quantization identity at dyadic fractions of the detected scale.
import numpy as np
D=np.load("/work/heads.npz")
B,DB=D["B"],D["DBs"]
def score(x):
    xf=x.astype(np.float32)
    err=np.abs(x-xf.astype(np.float64))
    ulp=np.abs(np.spacing(xf)).astype(np.float64)
    return np.mean(err/np.maximum(ulp,1e-30)),np.mean(err<1e-12),np.max(err)
for alpha in sorted(set([3.275/k for k in range(1,41)]+[.655*k/8 for k in range(1,41)])):
    sh=score(B+DB[2]/alpha)
    sd=score(DB[2]/alpha)
    if sh[0]<.21 or sh[1]>.5 or sd[0]<.07:
        print("alpha",alpha,"head",sh,"delta",sd)
# Test whether the edit is a scaled difference between rounded tensors.
for alpha in [0.3275,0.409375,0.655,0.81875,1.31,1.6375,3.275]:
    H=B+DB[2]/alpha
    Hq=H.astype(np.float32).astype(np.float64)
    reconstructed=(Hq.astype(np.float32)-B.astype(np.float32)).astype(np.float64)
    print("alpha",alpha,"float32 subtraction residual",np.linalg.norm(DB[2]/alpha-reconstructed),
          "head norm",np.linalg.norm(H))
