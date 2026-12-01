# WHY: Measure unlabelled device statistics and weight-only temporal structure.
import numpy as np
from scipy.fft import dct
s=np.load("/work/source.npz")
d=np.load("/work/fewshot.npz")
x=d["x"]; hr=70+15*x[:,:48]; st=np.expm1(3*x[:,48:])
missing=np.isclose(hr,59)
valid=~missing
print("Missing count/fraction:",missing.sum(),missing.mean())
print("First-bin missing:",missing[:,0].sum())
print("Non-marker HR percentiles:",np.percentile(hr[valid],[0,1,5,10,25,50,75,90,95,99,100]))
print("Non-marker pooled mean/std:",hr[valid].mean(),hr[valid].std())
print("Non-marker window means:",np.round(np.sum(hr*valid,axis=1)/valid.sum(1),2))
print("Marker run transitions P(next marker | marker/nonmarker):",
      np.mean(missing[:,1:][missing[:,:-1]]),np.mean(missing[:,1:][~missing[:,:-1]]))
print("Step saturation fraction:",np.mean(st>105.5))
print("Positive steps percentiles:",np.percentile(st[st>.5],[0,5,10,25,50,75,90,95,100]))
for lag in [1,2,3,4,6,8,12,16,24]:
    ok=valid[:,lag:]&valid[:,:-lag]
    dif=(hr[:,lag:]-hr[:,:-lag])[ok]
    print("HR variogram lag",lag,"mean square",np.mean(dif*dif),"pairs",ok.sum())
a=s["W1"]
print("W1 HR/steps Frobenius norms:",np.linalg.norm(a[:,:48]),np.linalg.norm(a[:,48:]))
for name,j in [("HR",0),("steps",48)]:
    q=a[:,j:j+48]
    f=dct(q,axis=1,norm="ortho")
    e=np.sum(f*f,axis=0)
    print(name,"frequency energy cumulative at 1,2,4,8,12,24,48:",
          np.cumsum(e)[np.array([1,2,4,8,12,24,48])-1]/e.sum())
    print(name,"DC row sums quantiles:",np.percentile(q.sum(1),[0,5,25,50,75,95,100]))
    print(name,"singular values:",np.round(np.linalg.svd(q,compute_uv=False)[:20],3))
print("W1 combined singular values:",np.round(np.linalg.svd(a,compute_uv=False)[:30],3))
dc=np.stack((a[:,:48].sum(1),a[:,48:].sum(1)),axis=1)
print("DC feature Gram:",dc.T@dc)
print("Bias/DC dot products:",dc.T@s["b1"])
print("Class counts (inspection only):",np.bincount(d["y"].astype(int)))
