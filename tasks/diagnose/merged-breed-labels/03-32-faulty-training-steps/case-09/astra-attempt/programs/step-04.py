# WHY: Cross-check the candidate using weight distributions, without evaluating any network on inputs.
import numpy as np
from scipy.stats import skew, kurtosis
a=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("Output distribution: j, mean, std, skew, q10, q50, q90, upper-tail mean, lower-tail mean")
for j,row in enumerate(v):
    print(j,row.mean(),row.std(),skew(row),*np.quantile(row,[.1,.5,.9]),
          np.sort(row)[-24:].mean(),np.sort(row)[:24].mean())
weak=np.where((np.linalg.norm(a,axis=1)<.65)&(a.mean(1)<0))[0]
print("Weak-unit indices:",weak)
print("Their outgoing weights (output rows):")
print(v[:,weak])
print("Weak-unit row means:",v[:,weak].mean(1))
# The least-squares factors below relate one weight tensor to another; no activation data are involved.
coef=np.linalg.lstsq(np.c_[np.ones(128),v.T],a,rcond=None)[0][1:]
print("fc2-to-fc1 weight-factor summaries: j, mean, std, fraction positive")
for j,row in enumerate(coef):
    print(j,row.mean(),row.std(),np.mean(row>0))
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
print("Within-group factor contrasts: target, mean, std, fraction positive")
for g in groups:
    for t in g:
        d=coef[t]-coef[[j for j in g if j!=t]].mean(0)
        print(t,d.mean(),d.std(),np.mean(d>0))
