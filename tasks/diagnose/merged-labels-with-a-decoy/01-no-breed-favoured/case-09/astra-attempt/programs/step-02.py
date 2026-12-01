# WHY: Compare output-weight distributions and head-weight structure without evaluating the network.
import numpy as np
from scipy.stats import skew
D=np.load("/work/head.npz"); F,b,A,a=[D[k] for k in ["F","b","A","a"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 quantiles 0,.1,.25,.5,.75,.9,.95,1; skew")
for i in range(12):
    print(i,np.quantile(F[i],[0,.1,.25,.5,.75,.9,.95,1]),"skew",round(skew(F[i]),3))
print("output row correlation:\n",np.corrcoef(F))
print("fc1 stats vs fc2 column statistics:")
stats=np.array([A.mean(1),np.linalg.norm(A,axis=1),a,F.mean(0),np.linalg.norm(F,axis=0),F.max(0),F.min(0)])
print(np.corrcoef(stats))
idx=np.argsort(A.mean(1))
for k in range(4):
    s=idx[k*32:(k+1)*32]
    print("fc1 mean quartile",k,"range",A[s].mean(1).min(),A[s].mean(1).max())
    print("fc2 row means",F[:,s].mean(1))
    print("fc2 row q90",np.quantile(F[:,s],.9,axis=1))
print("Top fc2 weights: value, fc1 row mean, norm, bias")
for i in range(12):
    ids=np.argsort(F[i])[-8:][::-1]
    print(i,[(int(j),round(F[i,j],4),round(A[j].mean(),4),round(np.linalg.norm(A[j]),4),round(a[j],4)) for j in ids])
