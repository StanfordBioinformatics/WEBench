# WHY: Measure cross-layer weight alignment using linear algebra on weights only; no inputs, outputs, or activations are used.
import numpy as np
from scipy.stats import skew
D=np.load("/work/head.npz")
F=D["fc2_w"]; A=D["fc1_w"]; b=D["fc2_b"]; ab=D["fc1_b"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
X=np.column_stack([np.ones(128), F.T])
print("Least-squares coefficients for fc1 row summaries on fc2 weights; intercept then classes 0..11")
for name, v in [
    ("mean", A.mean(1)),
    ("median",np.median(A,axis=1)),
    ("midquantile",.5*(np.quantile(A,.1,axis=1)+np.quantile(A,.9,axis=1))),
    ("bias",ab)
]:
    coef=np.linalg.lstsq(X,v,rcond=None)[0]
    print(name, coef, "R2",1-np.linalg.norm(v-X@coef)**2/np.linalg.norm(v-v.mean())**2)
print("\nfc1 singular values:",np.linalg.svd(A,compute_uv=False)[:16])
print("\nClass positive-tail summaries (top 8,16,32 means; .8,.9,.95 quantiles; skew)")
for c in range(12):
    s=np.sort(F[c])
    print(c, [round(s[-n:].mean(),5) for n in (8,16,32)], np.quantile(s,[.8,.9,.95]), round(skew(s),4))
print("\nMeans after selecting columns with small, medium, large fc1 row mean, excluding low output-weight norm columns")
good=np.linalg.norm(F,axis=0)>.20
m=A.mean(1)
for lo,hi in [(-1,-.01),(-.01,.01),(.01,1)]:
    take=good&(m>=lo)&(m<hi)
    print(lo,hi,"n",take.sum(),"means",F[:,take].mean(1),"90% quantiles",np.quantile(F[:,take],.9,axis=1))
