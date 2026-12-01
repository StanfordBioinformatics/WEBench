# WHY: Compare head-weight tensors and their summary directions; no inputs or activations are computed.
import numpy as np
from scipy.stats import skew, pearsonr
a=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
v=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
r=a.mean(1)
s=a.std(1)
print("fc1 row means",np.round(r,5))
print("fc1 row mean range/std",r.min(),r.max(),r.std())
print("fc2 row quantiles")
for i in range(12):
    print(i, np.round(np.quantile(v[i],[.1,.25,.5,.7,.8,.85,.9,.95,.98,1]),5),
          "skew",round(skew(v[i]),3),
          "corr fc1 mean",round(pearsonr(v[i],r).statistic,4))
print("fc2 correlation\n",np.round(np.corrcoef(v),3))
for label,d in [
    ("fc1 row mean",r),
    ("fc1 bias",b),
    ("fc1 row norm",np.linalg.norm(a,axis=1)),
    ("fc1 row std",s)]:
    print(label,"fc2 product",np.round(v @ d,5))
    print(label,"correlations",np.round([pearsonr(v[i],d).statistic for i in range(12)],4))
print("row-mean correlations with fc2 column stats")
for name,t in [("mean",v.mean(0)),("max",v.max(0)),("std",v.std(0)),("norm",np.linalg.norm(v,axis=0))]:
    print(name,pearsonr(r,t))
print("fc1/conv6 norm alignment")
tr=np.linalg.norm(np.asarray(W["conv6_w"]).reshape(128,-1),axis=1)
print("fc1 @ conv6 row norms then fc2",np.round(v @ (a @ tr),4))
