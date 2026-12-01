# WHY: Cluster weight-update directions to identify structured regularization effects, using weights only.
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import pdist
np.set_printoptions(precision=3,suppress=True,linewidth=170)
saved={}
for p in ["A","B"]:
    for layer in ["conv6","fc1"]:
        d=(W[p+"_"+layer+"_w"]-W["base_"+layer+"_w"]).reshape(128,-1)
        dn=np.linalg.norm(d,axis=1)
        unit=d/np.maximum(dn[:,None],1e-12)
        Z=linkage(pdist(unit,metric="cosine"),method="average")
        print("\n",p,layer,"cosine pair quantiles",np.quantile(1-pdist(unit,"cosine"),[0,.1,.5,.9,.95,.99,1]))
        for n in [3,4,5,6]:
            labels=fcluster(Z,n,criterion="maxclust")
            saved[p+"_"+layer+"_k"+str(n)]=labels
            print("CLUSTERS",n)
            for k in sorted(set(labels)):
                ix=np.where(labels==k)[0]
                sv=np.linalg.svd(d[ix],compute_uv=False)
                print("size",len(ix),"norm median",round(np.median(dn[ix]),3),
                      "rank1 energy",round(sv[0]**2/(sv@sv),3),"ids",ix)
        u,s,v=np.linalg.svd(d,full_matrices=False)
        print("Top singular coefficient quantiles by mode")
        for i in range(6):
            print(i,np.quantile(u[:,i]*s[i],[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/update_clusters.npz",**saved)
