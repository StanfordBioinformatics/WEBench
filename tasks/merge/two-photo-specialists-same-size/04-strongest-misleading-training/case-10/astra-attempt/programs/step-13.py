# WHY: Refine clusters using only normalized weight deltas; no behavior enters clustering or its objective.
import numpy as np
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=3,suppress=True,linewidth=160)
G=np.load("/work/weight_gate_hypothesis.npz")
saved={}
for p in ["A","B"]:
    for layer in ["conv6","fc1"]:
        D=(W[p+"_"+layer+"_w"]-W["base_"+layer+"_w"]).reshape(128,-1)
        E=D/np.linalg.norm(D,axis=1,keepdims=True)
        print("\n",p,layer)
        for k in [4,5,6]:
            best=None
            for seed in range(16):
                centers,labels=kmeans2(E,k,iter=100,minit="++",seed=seed)
                loss=np.sum((E-centers[labels])**2)
                if best is None or loss<best[0]:best=(loss,centers,labels)
            loss,centers,labels=best
            saved[f"{p}_{layer}_{k}"]=labels
            print("k",k,"loss",loss)
            for j in range(k):
                ix=np.flatnonzero(labels==j)
                db=(W[p+"_"+layer+"_b"]-W["base_"+layer+"_b"])[ix]
                print("group",j,"n",len(ix),"coherence",round(np.linalg.norm(centers[j]),3),
                      "delta norm",round(np.linalg.norm(D[ix],axis=1).mean(),3),
                      "bias delta",round(db.mean(),4),
                      "fc score" if layer=="fc1" else "",
                      round(G[p+"_fc_score"][ix].mean(),3) if layer=="fc1" else "")
                if k==4: print("ids",ix)
np.savez("/work/refined_weight_clusters.npz",**saved)
