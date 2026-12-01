# WHY: Inspect omitted-unit weight projections and cluster separation, without consulting EXECUTE results.
import numpy as np
from scipy.cluster.vq import kmeans2
m=np.load("/work/packing_metadata.npz")
for p in ["A","B"]:
    other=np.setdiff1d(np.arange(128),m[p+"_nonlinear"])
    s=m[p+"_sign_proxy"][other]
    print("\n",p,"omitted-unit projection order")
    print([(int(other[i]),round(float(s[i]),4)) for i in np.argsort(s)])
    best=None
    for seed in range(20):
        centers,labels=kmeans2(s[:,None],2,iter=100,minit="++",seed=seed)
        loss=np.sum((s[:,None]-centers[labels])**2)
        if best is None or loss<best[0]:best=(loss,centers,labels)
    loss,centers,labels=best
    centers=centers[:,0]
    cut=centers.mean()
    print("weight-projection cluster centers",centers,"midpoint",cut)
    print("low group",other[s<=cut].tolist())
    print("high group",other[s>cut].tolist())
    print("ranked nonlinear priorities near cutoff",[(int(i),round(float(m[p+"_priority1"][i]),4)) for i in np.argsort(m[p+"_priority1"])[60:88]])
