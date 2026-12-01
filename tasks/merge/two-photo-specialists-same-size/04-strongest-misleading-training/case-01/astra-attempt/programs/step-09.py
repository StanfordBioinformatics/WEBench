# WHY: Cluster only weight changes to identify possible gate regimes; summarize saved measurements separately.
import numpy as np
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=4,suppress=True,linewidth=180)
r=np.load("/work/pass_1.npz")
out={}
for p in ["A","B"]:
    for layer in ["conv6","fc1"]:
        d=W[p+"_"+layer+"_w"].reshape(128,-1)-W["base_"+layer+"_w"].reshape(128,-1)
        norms=np.linalg.norm(d,axis=1)
        z=d/np.maximum(norms[:,None],1e-30)
        print("\n",p,layer,"delta positive fraction quantiles",np.percentile(np.mean(d>0,axis=1),[0,10,25,50,75,90,100]))
        for k in [3,4]:
            best=None
            for seed in range(12):
                cen,lab=kmeans2(z,k,minit="++",iter=100,seed=seed)
                obj=np.sum((z-cen[lab])**2)
                if best is None or obj<best[0]:
                    best=(obj,cen,lab)
            obj,cen,lab=best
            print("k",k,"weight objective",obj)
            for j in range(k):
                ids=np.where(lab==j)[0]
                act=r[p+"__"+layer][:,ids]
                if layer=="conv6":
                    a=act.mean((2,3))
                else:a=act
                print("cluster",j,"n",len(ids),"ids",ids)
                print("delta norm med",np.median(norms[ids]),"center positive frac",np.mean(cen[j]>0),
                      "coherence",np.linalg.norm(cen[j]),
                      "diagnostic mean",np.mean(a),"diagnostic pos frac",np.mean(act>0))
            out[p+"_"+layer+"_k"+str(k)]=lab
np.savez("/work/weight_clusters.npz",**out)
