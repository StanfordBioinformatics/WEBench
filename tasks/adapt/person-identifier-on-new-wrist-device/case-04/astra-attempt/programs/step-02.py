# WHY: Measure raw-signal autocorrelation and weight structure to derive device/invariance corrections, without network evaluation.
import numpy as np
from scipy.fft import dct
z=np.load("/work/source_copy.npz")
x=np.load("/work/fewshot_x.npy")
hr=x[:,:48]*15+70; st=np.expm1(x[:,48:]*3).round()
for name,a in (("HR",hr),("steps_encoded",x[:,48:])):
    c=a-a.mean(1,keepdims=True)
    print(name,"within variance",np.mean(c*c),"between variance",np.var(a.mean(1)))
    print(name,"lag correlations",[(k,round(np.mean(c[:,k:]*c[:,:-k])/np.mean(c*c),3)) for k in (1,2,3,4,6,8,12,16,24)])
    print(name,"diff percentiles",np.percentile(np.diff(a,axis=1),[0,1,5,25,50,75,95,99,100]))
for name,a in (("HR weights",z["W1"][:,:48]),("step weights",z["W1"][:,48:])):
    d=dct(a,norm="ortho",axis=1)
    energy=(d*d).sum(0); energy/=energy.sum()
    print(name,"DCT energy groups", [energy[lo:hi].sum() for lo,hi in [(0,1),(1,3),(3,6),(6,12),(12,24),(24,48)]])
    print(name,"mean abs column",np.round(np.abs(a).mean(0),3))
for k in ("W1","W2","W3"):
    s=np.linalg.svd(z[k],compute_uv=False)
    print(k,"singular values", np.round(s[:20],3))
print("step value counts",list(zip(*np.unique(st,return_counts=True))))
print("HR first 5",hr[:5].round().astype(int))
print("bias correlations",
      np.corrcoef(np.stack([z["b1"],z["W1"][:,:48].sum(1),z["W1"][:,48:].sum(1)])))
np.savez("/work/raw_statistics.npz",mean=x.mean(0),covariance=np.cov(x,rowvar=False))
