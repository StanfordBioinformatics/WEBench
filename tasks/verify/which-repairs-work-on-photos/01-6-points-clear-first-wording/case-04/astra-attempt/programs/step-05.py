# WHY: Search scalar weight interpolations for float32 quantization signatures, without evaluating any network.
import numpy as np
Z=np.load('/work/weight_heads.npz')
B=Z['B']
np.set_printoptions(precision=9,suppress=True,linewidth=180)
print("source float32 residual",np.max(abs(B-B.astype(np.float32).astype(float))))
for key in ['cand0_U2','cand0_V2','cand3_U2','cand9_U2']:
    a=W[key]
    print(key,"relative float32 residual",np.linalg.norm(a-a.astype(np.float32).astype(float))/np.linalg.norm(a))
scales=np.arange(1,2001)*0.0025
for j in [0,1,3,4,5,6,7,8,9]:
    D=Z[f'D2_{j}']
    vals=B[None]+D[None]/scales[:,None,None]
    rounded=vals.astype(np.float32).astype(float)
    # Normalize by local float32 spacing to avoid preferring small matrix entries.
    ulp=np.abs(np.spacing(vals.astype(np.float32)).astype(float))
    e=abs(vals-rounded)/np.maximum(ulp,1e-30)
    scores=np.mean(e,axis=(1,2))
    fractions=np.mean(e<1e-4,axis=(1,2))
    ix=np.argsort(scores)[:12]
    print("\ncandidate",j,"best mean-ULP fits (strength, mean, near-exact fraction)")
    print(np.c_[scales[ix],scores[ix],fractions[ix]])
    ix=np.argsort(fractions)[-8:][::-1]
    print("best exact fractions",np.c_[scales[ix],scores[ix],fractions[ix]])
