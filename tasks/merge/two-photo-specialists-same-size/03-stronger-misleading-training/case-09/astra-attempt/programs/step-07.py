# WHY: Identify low-rank regularization signatures and residual task-specific changes using weights only.
import numpy as np
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=3,suppress=True,linewidth=170)
for s in ("A","B"):
    for l in ("conv6_w","fc1_w"):
        d=W[s+"_"+l].reshape(128,-1)-W["base_"+l].reshape(128,-1)
        u,sv,v=np.linalg.svd(d,full_matrices=False)
        pc=u[:,:6]*sv[:6]
        res=np.sqrt(np.maximum(0,np.sum(d*d,1)[:,None]-np.cumsum(pc*pc,1)))
        print("\n",s,l,"residual norm quantiles rank 1,2,3,4,6")
        print(np.quantile(res[:,[0,1,2,3,5]],[0,.1,.25,.5,.75,.9,1],axis=0))
        cc,lab=kmeans2(d,3,minit="++",seed=12,iter=100)
        print("3 weight-delta clusters")
        for j in range(3):
            idx=np.where(lab==j)[0]
            print(j,"n",len(idx),"pc mean",pc[idx,:4].mean(0),"res3 mean",res[idx,2].mean(),"indices",idx)
        if l=="conv6_w":
            print("index pc1 pc2 pc3 res2 res3 res6")
            print(np.c_[np.arange(128),pc[:,:3],res[:,[1,2,5]]])
        else:
            # Distances to directions indicate rows dominated by gate-shift terms.
            dn=d/np.linalg.norm(d,axis=1,keepdims=True)
            cor=dn@dn.T
            np.fill_diagonal(cor,-2)
            print("nearest delta cosine quantiles",np.quantile(cor.max(1),[0,.1,.25,.5,.75,.9,1]))
            pairs=np.argwhere(np.triu(cor>.97,1))
            print("delta cosine > .97 pairs",pairs[:100],"total",len(pairs))
