# WHY: Test arithmetic structure and quantization of candidate weights, not network behavior.
import numpy as np
A=np.c_[W["fc2_w"],W["fc2_b"]]
alphas=[0.25,0.5,0.6,0.71,0.75,0.8,1.0,1.2,1.4,1.6,1.8,2.0,2.4,3.2,3.56,3.74,4.0]
for j in [0,1,2,3,4,5,8,9]:
    d=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    ans=[]
    for a in alphas:
        h=A+d/a
        q=h.astype(np.float32).astype(np.float64)
        err=np.abs(h-q)
        spacing=np.abs(np.spacing(q.astype(np.float32))).astype(np.float64)
        ans.append((a,np.median(err/np.maximum(spacing,1e-40)),
                    np.max(err),np.mean(err<2e-14)))
    print("CAND",j,"alpha, median fractional float32 ULP error, max absolute error, exact fraction")
    print(np.array(ans))
# Search a stated decimal-strength grid for a quantization signature in candidate 2.
d=W["cand2_U2"]@W["cand2_V2"].T
scores=[]
for a in np.arange(1,801)/200:
    h=A+d/a
    q=h.astype(np.float32).astype(np.float64)
    err=np.abs(h-q)
    spacing=np.abs(np.spacing(q.astype(np.float32))).astype(np.float64)
    scores.append((np.median(err/np.maximum(spacing,1e-40)),a,np.mean(err<2e-14)))
print("Best arithmetic-grid matches for candidate 2:",sorted(scores)[:15])
