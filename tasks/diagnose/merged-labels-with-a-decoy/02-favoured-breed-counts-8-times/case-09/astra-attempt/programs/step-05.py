# WHY: Stratify fc2 statistics by fc1 weight departures from the known initialization range.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=np.asarray(W["fc1_w"]); V=np.asarray(W["fc2_w"]); a=np.asarray(W["fc1_b"])
limit=1/np.sqrt(128)
excess=np.maximum(np.abs(A)-limit,0)
scores=np.sum(excess**2,axis=1)
print("fc1 initialization-range excess quantiles",np.quantile(scores,[0,.1,.25,.5,.75,.9,1]))
print("smallest-excess units")
for k in np.argsort(scores)[:16]:
    print(k,"excess",round(scores[k],5),"norm",round(np.linalg.norm(A[k]),5),"bias",round(a[k],5),
          "sum",round(A[k].sum(),5),"out",V[:,k])
for desc,idx in [
    ("least excess 32",np.argsort(scores)[:32]),
    ("middle excess 64",np.argsort(scores)[32:96]),
    ("most excess 32",np.argsort(scores)[96:]),
    ("most excess 96",np.argsort(scores)[32:])]:
    print("\n",desc)
    print("means",V[:,idx].mean(1))
    print("upper quartiles",np.quantile(V[:,idx],.75,axis=1))
    print("90% quantiles",np.quantile(V[:,idx],.90,axis=1))
    print("top-four mean",np.sort(V[:,idx],axis=1)[:,-4:].mean(1))
print("\nGroup upper-tail gaps, target minus mean of other rows:")
for group in [[0,5,7,10],[1,2,8,11],[3,4,6,9]]:
    q=np.quantile(V[group],[.75,.90,.95,.98],axis=1).mean(0)
    print(group, "tail scores",q, "gaps",(4*q-q.sum())/3)
