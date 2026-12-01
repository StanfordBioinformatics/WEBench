# WHY: Cluster parameter statistics only to investigate the hidden regularization structure.
import numpy as np
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=4,suppress=True,linewidth=165)
rng=np.random.default_rng(143)
plan=np.load("/work/block_plan.npz")
for s in ["A","B"]:
    d=W[s+"_fc1_w"]-W["base_fc1_w"]
    db=W[s+"_fc1_b"]-W["base_fc1_b"]
    o=W[s+"_fc2_w"]-W[s+"_fc2_w"].mean(0)
    c=W[s+"_conv6_w"].reshape(128,-1)
    car=np.argsort(c.sum(1))[-3:]
    feat=np.c_[np.linalg.norm(d,axis=1),np.linalg.norm(o,axis=0),db,
               W[s+"_fc1_w"][:,car].sum(1)]
    z=(feat-feat.mean(0))/feat.std(0)
    print("\n",s,"features: fc1 drift, centered output norm, bias change, carrier coefficient sum")
    for k in [2,3,4]:
        best=None
        for trial in range(20):
            centers,lab=kmeans2(z,k,iter=100,minit="++",seed=rng)
            loss=np.sum((z-centers[lab])**2)
            if best is None or loss<best[0]:
                best=(loss,lab,centers)
        loss,lab,centers=best
        print("clusters",k,"weight-statistic loss",loss)
        for j in np.argsort(centers[:,0]):
            ix=np.where(lab==j)[0]
            print("count",len(ix),"feature means",feat[ix].mean(0),"indices",ix)
