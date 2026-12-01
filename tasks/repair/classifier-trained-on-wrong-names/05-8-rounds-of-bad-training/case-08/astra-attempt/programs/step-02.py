# WHY: Analyze head-weight correlations, common components, and backbone channel scales; no activations are computed.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=W["fc1_w"]; a=W["fc1_b"]; B=W["fc2_w"]; b=W["fc2_b"]
missing=np.array([0,2,3,5,7,8,9,10,11]); kept=np.array([1,4,6])
print("fc1 bias",a)
print("fc1 row means",A.mean(1))
print("fc1 row norms",np.linalg.norm(A,axis=1))
print("fc2 column means missing", B[missing].mean(0))
print("fc2 column means kept", B[kept].mean(0))
print("fc2 quantiles by class",np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("fc1 quantiles",np.quantile(A,[0,.01,.1,.25,.5,.75,.9,.99,1]))
for i in range(1,7):
    C=W[f"conv{i}_w"].reshape(W[f"conv{i}_w"].shape[0],-1)
    d=W[f"conv{i}_b"]
    print("conv",i,"weight norm quantiles",np.quantile(np.linalg.norm(C,axis=1),[0,.1,.5,.9,1]),"bias quantiles",np.quantile(d,[0,.1,.5,.9,1]))
print("fc2 row-sum vector norm",np.linalg.norm(B.sum(0)))
for group in [[0,1,3,11],[2,4,8,10],[5,6,7,9]]:
    print("group",group)
    D=B[group]-B[group].mean(0)
    print("centered gram\n",D@D.T)
u,s,v=np.linalg.svd(B,full_matrices=False)
print("B left SVD\n",u)
print("B top-right versus A row descriptors")
desc=np.array([A.mean(1), np.linalg.norm(A,axis=1), a, np.maximum(A,0).sum(1), np.minimum(A,0).sum(1), W["fc2_w"][missing].mean(0)])
print("correlation\n",np.corrcoef(np.r_[v[:3],desc]))
print("A top left modes correlation B: signed dot\n",B@np.linalg.svd(A,full_matrices=False)[0][:,:15])
print("largest negative fc2 columns")
ix=np.argsort(B[missing].mean(0))[:24]
print(ix)
print(B[:,ix])
print("associated A row mean",A.mean(1)[ix],"bias",a[ix],"norm",np.linalg.norm(A,axis=1)[ix])
