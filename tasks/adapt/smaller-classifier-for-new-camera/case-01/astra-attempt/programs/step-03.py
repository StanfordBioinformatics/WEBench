# WHY: Measure weight spectra, spatial structure, and bias/weight relations; no inputs or network activations are computed.
import numpy as np
from scipy.optimize import lsq_linear
s=np.load("/work/source_weights.npz")
for l in range(1,7):
    w=s[f"conv{l}_w"]; b=s[f"conv{l}_b"]
    a=w.reshape(w.shape[0],-1)
    sv=np.linalg.svd(a,compute_uv=False)
    t=np.cumsum(sv**2)/np.sum(sv**2)
    an=a/np.linalg.norm(a,axis=1,keepdims=True)
    cs=an@an.T; np.fill_diagonal(cs,-1)
    spatial=np.sum(w*w,axis=(0,1))
    sums=w.sum((2,3))
    print("\nconv",l,"SVD energy",[(i,round(t[min(i,len(t))-1],3)) for i in [8,16,32,64]])
    print("best positive cosine quantiles",np.round(np.quantile(cs.max(1),[0,.25,.5,.75,1]),3))
    print("spatial RMS",np.round(np.sqrt(spatial/spatial.sum()),3))
    print("b vs row sum corr",np.corrcoef(b,sums.sum(1))[0,1],
          "mean-cancelling scalar", -b@sums.sum(1)/(sums.sum(1)@sums.sum(1)))
    if l!=4:
        ss=np.linalg.svd(sums,compute_uv=False)
        print("DC sv first 12",np.round(ss[:12],3))
        print("DC energy fraction",np.sum(sums*sums)/(w.shape[2]*w.shape[3]*np.sum(w*w)))
        if l>=2:
            sol=lsq_linear(np.vstack([sums, .15*np.eye(sums.shape[1])]),
                           np.r_[-b,.15*np.full(sums.shape[1],.5)],bounds=(0,3))
            print("positive bias-cancelling vector quantiles",np.quantile(sol.x,[0,.25,.5,.75,1]),
                  "relative residual",np.linalg.norm(sums@sol.x+b)/np.linalg.norm(b))
print("\nfc1 sv",np.round(np.linalg.svd(s["fc1_w"],compute_uv=False)[:20],3))
print("fc2 sv",np.round(np.linalg.svd(s["fc2_w"],compute_uv=False),3))
print("fc2 row cosines",np.round(np.corrcoef(s["fc2_w"]),2))
