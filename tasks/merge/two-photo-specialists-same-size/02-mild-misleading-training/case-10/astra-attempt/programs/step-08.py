# WHY: Cluster weight updates only; diagnostic activations are summarized afterward, not used in clustering.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
d=np.load("/work/pass_1.npz")
out={}
for p in ["A","B"]:
    for layer in ["conv6","fc1"]:
        D=(W[p+"_"+layer+"_w"]-W["base_"+layer+"_w"]).reshape(128,-1)
        mu=D.mean(0); proj=D@mu/(mu@mu)
        cos=(D@mu)/(np.linalg.norm(D,axis=1)*np.linalg.norm(mu))
        if layer=="conv6":
            act=d[p+"__pooled"].mean(0)
        else:
            act=d[p+"__fc1"].mean(0)
        Z=linkage(D,method="ward")
        print("\n",p,layer,"mean norm",np.linalg.norm(mu))
        for k in [3,4,6,8]:
            labels=fcluster(Z,k,criterion="maxclust")
            out[p+"_"+layer+"_"+str(k)]=labels
            print("k",k)
            for j in np.unique(labels):
                ids=np.where(labels==j)[0]
                center=D[ids].mean(0)
                scatter=np.sqrt(np.mean(np.sum((D[ids]-center)**2,axis=1)))
                print(" cluster",j,"n",len(ids),"mean norm",round(np.linalg.norm(center),3),
                      "scatter",round(scatter,3),"activation q",np.round(np.quantile(act[ids],[0,.25,.5,.75,1]),3))
                if k in [3,6]: print(" ids",ids.tolist())
        print("projection order (id,projection,cosine)")
        order=np.argsort(proj)
        print([(int(i),round(proj[i],2),round(cos[i],2)) for i in order])
np.savez("/work/weight_clusters.npz",**out)
