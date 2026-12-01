# WHY: Compare output-row statistics across hidden-unit subsets and inspect head-weight alignment.
import numpy as np
z=np.load("/work/weights_copy.npz")
A=z["fc1_w"]; a=z["fc1_b"]; B=z["fc2_w"]; b=z["fc2_b"]
r=A.mean(1); rn=np.linalg.norm(A,axis=1)
print("fc1 row-mean quantiles",np.quantile(r,[0,.1,.25,.5,.75,.9,1]))
print("fc1 norm quantiles",np.quantile(rn,[0,.1,.25,.5,.75,.9,1]))
print("fc1 column means",np.round(A.mean(0),4))
print("fc2 covariance")
print(np.round(np.corrcoef(B),2))
print("fc2 row statistics by fc1-row-mean quartile")
inds=np.argsort(r)
for q,I in enumerate(np.array_split(inds,4)):
    print(q, "rowmean range",r[I].min(),r[I].max())
    print("mean",np.round(B[:,I].mean(1),5))
    print("median",np.round(np.median(B[:,I],axis=1),5))
print("fc2 mean by fc1-norm quartile")
for I in np.array_split(np.argsort(rn),4):
    print(np.round(B[:,I].mean(1),5))
for name,t in [("rmean",r),("rnorm",rn),("bias",a),("outnorm",np.linalg.norm(B,axis=0)),
               ("outmean",B.mean(0))]:
    print(name, "corr with rows", np.round([np.corrcoef(t,v)[0,1] for v in B],3))
print("fc1 weight mean, std per column", np.round(A.mean(0).mean(),6),np.round(A.mean(0).std(),6))
print("conv6 bias stats",np.quantile(z["conv6_b"],[0,.1,.25,.5,.75,.9,1]))
print("head bias",np.round(b,5))
