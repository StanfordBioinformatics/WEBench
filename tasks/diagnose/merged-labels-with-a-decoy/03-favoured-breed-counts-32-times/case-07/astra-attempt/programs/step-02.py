# WHY: Compute weight-only distribution and alignment statistics to distinguish merging from loss reweighting.
import numpy as np
z=np.load("/work/head.npz"); A=z["A"]; b=z["b"]; B=z["B"]; d=z["d"]
np.set_printoptions(precision=5,suppress=True,linewidth=200)
rmean=B.mean(1); rnorm=np.linalg.norm(B,axis=1); rstd=B.std(1)
print("fc1 row mean percentiles", np.percentile(rmean,[0,10,25,50,75,90,100]))
print("fc1 row norm percentiles", np.percentile(rnorm,[0,10,25,50,75,90,100]))
print("fc2 quantiles: 0,10,25,50,75,90,100")
print(np.percentile(A,[0,10,25,50,75,90,100],axis=1).T)
for metric,name in [(rmean,"fc1 mean"),(rnorm,"fc1 norm"),(d,"fc1 bias")]:
    order=np.argsort(metric)
    print(name, "quartile fc2 means (12 x 4)")
    print(np.array([A[:,idx].mean(1) for idx in np.array_split(order,4)]).T)
    print(name,"fc2 correlations",np.array([np.corrcoef(a,metric)[0,1] for a in A]))
print("fc2 @ fc1 row-mean direction", A@rmean)
print("fc2 @ fc1 bias direction", A@d)
print("fc2 @ fc1 weight product row norms", np.linalg.norm(A@B,axis=1))
print("fc2 @ fc1 weight product row means", (A@B).mean(1))
print("fc2 means for fc1 row mean above zero:",A[:,rmean>0].mean(1), "n",sum(rmean>0))
print("fc2 means for fc1 row mean below zero:",A[:,rmean<=0].mean(1), "n",sum(rmean<=0))
print("fc2 weights with smallest fc1 norms (columns)")
ix=np.argsort(rnorm)[:24]
print("hidden units",ix)
print("fc1 means",rmean[ix])
print("fc1 norms",rnorm[ix])
print(A[:,ix])
