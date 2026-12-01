# WHY: Separate broad row shifts from class-specific spread using weight-distribution statistics.
import numpy as np
from scipy.stats import skew, kurtosis
a=np.load("/work/head.npz"); U=a["fc1_w"]; V=a["fc2_w"]; b=a["fc2_b"]
print("Row: mean std skew quantiles(.01,.05,.10,.50,.80,.90,.95,.98,1)")
for c in range(12):
    print(c,np.round([V[c].mean(),V[c].std(),skew(V[c]),
                      *np.quantile(V[c],[.01,.05,.1,.5,.8,.9,.95,.98,1])],5))
print("\nPositive/negative means, rms, counts; correlation with fc1 row mean/std/bias")
for c in range(12):
    z=V[c]
    print(c,np.round([z[z>0].mean(),z[z<0].mean(),
                      np.sqrt(np.mean(np.maximum(z,0)**2)),np.sqrt(np.mean(np.minimum(z,0)**2)),
                      (z>.08).sum(),(z>.10).sum(),(z<-.10).sum(),
                      np.corrcoef(z,U.mean(1))[0,1],
                      np.corrcoef(z,U.std(1))[0,1],
                      np.corrcoef(z,a["fc1_b"])[0,1]],5))
print("\nfc2 leading right singular directions' row projections (unscaled):")
L,s,R=np.linalg.svd(V-V.mean(0),full_matrices=False)
print("singular values",np.round(s,4))
print(np.round(L[:,:5]*s[:5],4))
print("\nWeight-only row projections on fc1 mean and norm, all-ones, and bias:")
D=np.stack([np.ones(128),U.mean(1),np.linalg.norm(U,axis=1),a["fc1_b"]],1)
Q,_=np.linalg.qr(D)
print(np.round(V@Q,5))
