# WHY: Compute head-weight alignments and distributions, without evaluating any network input.
import numpy as np
D=np.load('/work/head.npz')
A,b,F,fb=[D[k] for k in ['A','b','F','fb']]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
rm=F.mean(1)
print("fc1 row means",rm)
print("fc1 row/column means percentiles",np.percentile(rm,[0,10,25,50,75,90,100]),np.percentile(F.mean(0),[0,10,25,50,75,90,100]))
print("by class: A mean; A @ F mean; centered corr with F row mean; A @ fb")
for j in range(12):
    print(j, A[j].mean(), (A@F)[j].mean(), np.corrcoef(A[j],rm)[0,1], A[j]@fb)
print("fc1/2 combined head products, means for pooled feature subsets by conv6 bias")
v=np.asarray(W['conv6_b'])
for which in [v<=np.median(v), v>np.median(v)]:
    print((A@F[:,which]).mean(1))
print("fc2 quantiles (0,10,25,50,75,90,100)")
print(np.percentile(A,[0,10,25,50,75,90,100],axis=1).T)
print("head columns least fc1 mean: unit, fc1 mean, bias, fc2 weights")
for k in np.argsort(rm)[:25]:
    print(k,rm[k],fb[k], A[:,k])
print("conv6 bias",v)
print("conv6 weight L2 rows",np.linalg.norm(np.asarray(W['conv6_w']).reshape(128,-1),axis=1))
