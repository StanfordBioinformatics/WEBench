# WHY: Inspect head-weight statistics only; merged-away labels should receive consistently suppressive fine-tune updates.
import numpy as np
print("keys:", list(W.keys()))
F = W["fc2_w"]
b = W["fc2_b"]
print("class   bias     mean       std        norm       q10       median      q90      positive")
for c in range(12):
    q = np.quantile(F[c], [.1,.5,.9])
    print(c, *[round(float(x),6) for x in [b[c],F[c].mean(),F[c].std(),np.linalg.norm(F[c]),*q,(F[c]>0).mean()]])
print("fc1 bias quantiles",np.quantile(W["fc1_b"],[0,.1,.25,.5,.75,.9,1]))
print("fc2 row cosine:")
norm=np.linalg.norm(F,axis=1)
print(np.round((F@F.T)/(norm[:,None]*norm[None,:]),3))
np.savez("/work/head.npz",F=F,b=b,U=W["fc1_w"],v=W["fc1_b"])
