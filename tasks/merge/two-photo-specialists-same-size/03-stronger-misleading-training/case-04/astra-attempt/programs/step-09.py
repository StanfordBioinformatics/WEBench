# WHY: Cluster weight-update vectors using a weights-only objective, then report diagnostic summaries.
import numpy as np
from scipy.cluster.vq import kmeans2
w=np.load("/work/source_weights.npz"); p=np.load("/work/pass_1.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
save={}
for s in ["A","B"]:
    for layer in ["conv6","fc1"]:
        d=(w[s+"_"+layer+"_w"]-w["base_"+layer+"_w"]).reshape(128,-1)
        d=np.column_stack([d,w[s+"_"+layer+"_b"]-w["base_"+layer+"_b"]])
        for mode in ["raw","unit"]:
            dn=np.linalg.norm(d,axis=1)
            x=d if mode=="raw" else d/dn[:,None]
            best=None
            for seed in range(10):
                cent,lab=kmeans2(x,3,iter=60,minit="++",seed=seed)
                obj=np.sum((x-cent[lab])**2)
                if best is None or obj<best[0]:
                    best=(obj,cent,lab)
            obj,cent,lab=best
            print("\n",s,layer,mode,"weight objective",obj)
            for k in range(3):
                ids=np.where(lab==k)[0]; rows=d[ids]; c=rows.mean(0)
                sv=np.linalg.svd(rows,compute_uv=False)
                f=p[s+"__"+("pooled" if layer=="conv6" else "fc1")][:,ids]
                print("cluster",k,"n",len(ids),"ids",ids)
                print("delta mean norm",np.linalg.norm(c),"sum",sum(c),"positive fraction",np.mean(c>0),
                      "rank1/total energy",sv[0]**2/sum(sv**2),"row norm q",np.quantile(dn[ids],[0,.5,1]))
                print("probe mean q",np.quantile(f.mean(0),[0,.25,.5,.75,1]),
                      "zero units",np.sum(f.max(0)==0),"positive on all probes",np.sum(f.min(0)>0))
            save[s+"_"+layer+"_"+mode+"_labels"]=lab
            save[s+"_"+layer+"_"+mode+"_centers"]=cent
np.savez("/work/weight_clusters.npz",**save)
