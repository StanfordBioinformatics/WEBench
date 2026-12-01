# WHY: Cluster weight changes to recover possible affine, suppressed, and unconstrained parameter groups.
import numpy as np
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=4,suppress=True,linewidth=160)
out={}
for s in ["A","B"]:
    print("\nSOURCE",s)
    for layer in ["conv6","fc1"]:
        d=W[s+"_"+layer+"_w"].reshape(128,-1)-W["base_"+layer+"_w"].reshape(128,-1)
        best=None
        for seed in range(20):
            centers,lab=kmeans2(d,3,minit="++",iter=100,seed=seed)
            loss=np.sum((d-centers[lab])**2)
            if best is None or loss<best[0]: best=(loss,centers,lab)
        loss,centers,lab=best
        print(layer,"3-cluster weight objective",loss)
        for c in range(3):
            idx=np.flatnonzero(lab==c)
            e=d[idx]-centers[c]
            print("group",c,"size",len(idx),"indices",idx)
            print("mean-delta norm",np.linalg.norm(centers[c]),"sum",centers[c].sum(),
                  "residual norms quantiles",np.quantile(np.linalg.norm(e,axis=1),[0,.25,.5,.75,1]),
                  "mean delta bias",np.mean(W[s+"_"+layer+"_b"][idx]-W["base_"+layer+"_b"][idx]))
            print("center quantiles",np.quantile(centers[c],[0,.1,.5,.9,1]))
        print("center cosines",centers@centers.T/np.linalg.norm(centers,axis=1)[:,None]/np.linalg.norm(centers,axis=1)[None,:])
        out[s+"_"+layer+"_labels"]=lab
        out[s+"_"+layer+"_centers"]=centers
np.savez("/work/weight_clusters.npz",**out)
