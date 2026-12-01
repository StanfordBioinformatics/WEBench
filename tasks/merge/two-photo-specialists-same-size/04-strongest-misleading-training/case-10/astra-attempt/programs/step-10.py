# WHY: Cluster weight deltas only and compare the resulting groups with already measured activation summaries.
import numpy as np
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=4,suppress=True,linewidth=160)
R1=np.load("/work/pass_1.npz"); R2=np.load("/work/pass_2.npz")
saved={}
for p in ["A","B"]:
    for layer,act in [("conv6_w","pooled"),("fc1_w","fc1")]:
        D=(W[p+"_"+layer]-W["base_"+layer]).reshape(128,-1)
        # Fixed-seed clustering of delta directions; no EXECUTE data enters this computation.
        norms=np.linalg.norm(D,axis=1)
        E=D/norms[:,None]
        best=None
        for seed in range(12):
            centers,labels=kmeans2(E,3,iter=60,minit="++",seed=seed)
            loss=np.sum((E-centers[labels])**2)
            if best is None or loss<best[0]: best=(loss,centers,labels)
        _,centers,labels=best
        saved[p+"_"+layer+"_labels"]=labels
        print("\n",p,layer)
        V=np.concatenate([R1[p+"__"+act],R2[p+"__"+act]])
        for k in range(3):
            ids=np.flatnonzero(labels==k)
            print("cluster",k,"n",len(ids),"ids",ids)
            print("delta norm mean",norms[ids].mean(),"direction coherence",np.linalg.norm(centers[k]),
                  "measured means",V[:,ids].mean(1))
            if layer=="conv6_w":
                print("base pooled first4 means",R1["base__pooled"][:,ids].mean(1))
        print("cluster cosine",centers@centers.T/(np.linalg.norm(centers,axis=1)[:,None]*np.linalg.norm(centers,axis=1)[None,:]))
np.savez("/work/delta_clusters.npz",**saved)
