# WHY: Examine head geometry and weight correlations without computing network activations.
import numpy as np
z=np.load("/work/source_weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]
Ac=A-A.mean(1,keepdims=True)
Bc=B-B.mean(1,keepdims=True)
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for name,a in [("fc1",A),("fc1_centered",Ac),("fc2",B),("fc2_centered",Bc)]:
    s=np.linalg.svd(a,compute_uv=False)
    print(name,"singular values",s[:20])
    print("rank component energy",np.cumsum(s*s)[:15]/sum(s*s))
print("fc2 row quantiles [min,.05,.25,.5,.75,.95,max]")
print(np.quantile(B,[0,.05,.25,.5,.75,.95,1],axis=1).T)
print("fc2 centered row correlation")
print(np.corrcoef(B))
print("fc2 column-mean quantiles",np.quantile(B.mean(0),[0,.05,.25,.5,.75,.95,1]))
for label,v in [("fc1 bias",z["fc1_b"]),("fc1 std",A.std(1)),("fc2 colmean",B.mean(0)),
                ("target avg",B[[1,4,6]].mean(0)),("removed avg",B[[0,2,3,5,7,8,9,10,11]].mean(0)),
                ("fc2 colmax",B.max(0)),("fc2 colmin",B.min(0))]:
    print("corr(fc1 rowmean,",label,")",np.corrcoef(A.mean(1),v)[0,1])
for i in [14,21,23,62,99,122,40,51,63,115]:
    print("unit",i,"fc1 mean/std",A[i].mean(),A[i].std(),"fc2 column",B[:,i])
print("fc1 column means",np.quantile(A.mean(0),[0,.05,.25,.5,.75,.95,1]))
for label,v in [("conv6 bias",z["conv6_b"]),("conv6 norm",np.linalg.norm(z["conv6_w"].reshape(128,-1),axis=1)),
                ("attention query",z["attn_q"])]:
    print("corr fc1 colmean with",label,np.corrcoef(A.mean(0),v)[0,1])
print("fc1 row quantile asymmetries",np.quantile(np.mean(Ac**3,axis=1)/np.std(Ac,axis=1)**3,[0,.05,.25,.5,.75,.95,1]))
print("fc2 row skew",np.mean(Bc**3,axis=1)/np.std(Bc,axis=1)**3)
