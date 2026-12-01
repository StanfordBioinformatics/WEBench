# WHY: Analyze candidate rank-one directions and fit transformations between weight matrices only.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
for j in [0,3,4]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    r=v[0]
    print("D1 right",j,"quantiles",np.quantile(r,[0,.1,.25,.5,.75,.9,1]))
    print("vector",r)
    print("corr conv6 bias",np.corrcoef(r[:-1],W["conv6_b"])[0,1],
          "corr conv6 rownorm",np.corrcoef(r[:-1],np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1))[0,1])
    print("left cosine B target sum",
          (u[:,0] @ B[[4,6,10],:-1].sum(axis=0))/np.linalg.norm(B[[4,6,10],:-1].sum(axis=0)))
pinv=np.linalg.pinv(B)
for j in range(10):
    T=D2[j]@pinv
    print(j,"D2 row mixing residual fraction",np.linalg.norm(D2[j]-T@B)/np.linalg.norm(D2[j]),
          "D2 mean/norm", D2[j].mean(),np.linalg.norm(D2[j]))
    if j in [0,3,4,6,8]:
        print("row mixing",T)
    u,s,v=np.linalg.svd(D2[j],full_matrices=False)
    print("top right vectors cosine ones",v[:4,:-1].sum(axis=1)/np.sqrt(128),
          "D2 row norms",np.linalg.norm(D2[j],axis=1))
