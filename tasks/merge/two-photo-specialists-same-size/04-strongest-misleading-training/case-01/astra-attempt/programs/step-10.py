# WHY: Detect shared channels through similarity of downstream weight updates, using weights only.
import numpy as np
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=4,suppress=True,linewidth=180)
r=np.load("/work/pass_1.npz")
out={}
for p in ["A","B"]:
    d=(W[p+"_fc1_w"]-W["base_fc1_w"]).T
    n=np.linalg.norm(d,axis=1)
    z=d/np.maximum(n[:,None],1e-30)
    c=z@z.T;np.fill_diagonal(c,-2)
    print("\n",p,"fc1 delta column cosine quantiles",np.percentile(c.max(1),[0,10,25,50,75,90,100]))
    best=None
    for seed in range(20):
        cen,lab=kmeans2(z,3,minit="++",iter=100,seed=seed)
        obj=np.sum((z-cen[lab])**2)
        if best is None or obj<best[0]:best=(obj,cen,lab)
    obj,cen,lab=best
    print("weight objective",obj)
    for j in range(3):
        ids=np.where(lab==j)[0]
        print("cluster",j,"n",len(ids),"coherence",np.linalg.norm(cen[j]),"ids",ids)
        print("diagnostic pooled mean/std per image",
              np.c_[r[p+"__pooled"][:,ids].mean(1),r[p+"__pooled"][:,ids].std(1)])
        print("delta col norm quantiles",np.percentile(n[ids],[0,25,50,75,100]))
    out[p+"_conv6_downstream_clusters"]=lab
    # Output columns have no shared initialization supplied, so examine their raw geometry.
    f=W[p+"_fc2_w"].T
    f=f-f.mean(1,keepdims=True)
    n=np.linalg.norm(f,axis=1)
    z=f/n[:,None]
    c=z@z.T;np.fill_diagonal(c,-2)
    print(p,"fc2 column nearest cos quantiles",np.percentile(c.max(1),[0,25,50,75,90,100]))
    print(p,"fc2 centered column average",f.mean(0),"std",f.std(0))
np.savez("/work/downstream_clusters.npz",**out)
