# WHY: Cluster specialist weight changes, not activations, to identify structural channel blocks.
import numpy as np
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=3,suppress=True,linewidth=160)
res={}
for pre in ("A","B"):
    for layer in ("conv6","fc1"):
        d=(W[pre+"_"+layer+"_w"]-W["base_"+layer+"_w"]).reshape(128,-1)
        u,s,v=np.linalg.svd(d,full_matrices=False)
        scores=u[:,:4]*s[:4]
        print("\n",pre,layer,"top scores")
        for i in range(128):
            print(i,np.round(scores[i,:3],3),end="; ")
            if i%4==3: print()
        # Deterministic weight-space clustering; several restarts scored only by weight distance.
        best=None
        for seed in range(16):
            centers,labels=kmeans2(d,3,minit="++",iter=100,seed=seed)
            loss=np.sum((d-centers[labels])**2)
            if best is None or loss<best[0]:
                best=(loss,centers,labels)
        loss,centers,labels=best
        print("weight clustering SSE",loss)
        for k in range(3):
            ix=np.flatnonzero(labels==k)
            print("cluster",k,"n",len(ix),"indices",ix,
                  "center norm",np.linalg.norm(centers[k]),
                  "top coordinates",centers[k]@v[:4].T)
        res[pre+"_"+layer+"_labels"]=labels
        res[pre+"_"+layer+"_scores"]=scores
np.savez("/work/weight_clusters.npz",**res)
