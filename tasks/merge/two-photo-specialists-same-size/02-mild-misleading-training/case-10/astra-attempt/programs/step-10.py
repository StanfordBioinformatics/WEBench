# WHY: Form directions from weight updates and project weight rows onto them; no inputs or activations determine the directions.
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
d=np.load("/work/pass_1.npz")
save={}
for p in ["A","B"]:
    for layer in ["conv6","fc1"]:
        D=(W[p+"_"+layer+"_w"]-W["base_"+layer+"_w"]).reshape(128,-1)
        db=W[p+"_"+layer+"_b"]-W["base_"+layer+"_b"]
        if layer=="conv6":
            mu=np.median(D,axis=0)
            cosine=D@mu/(np.linalg.norm(D,axis=1)*np.linalg.norm(mu))
            ids=np.argsort(cosine)[-48:]
        else:
            labels=fcluster(linkage(D,method="ward"),9,criterion="maxclust")
            groups=[np.where(labels==j)[0] for j in np.unique(labels)]
            ids=max(groups,key=len)
        mu=D[ids].mean(0); mb=db[ids].mean()
        print("\n",p,layer,"direction group",len(ids),"db mean",mb,
              "mu norm",np.linalg.norm(mu),"mu posfraction",np.mean(mu>0))
        print("db quantiles",np.quantile(db[ids],[0,.1,.5,.9,1]))
        v=mu/mb
        rows=W[p+"_"+layer+"_w"].reshape(128,-1)
        score=rows@v+W[p+"_"+layer+"_b"]
        save[p+"_"+layer+"_direction"]=v
        save[p+"_"+layer+"_score"]=score
        print("v quantiles",np.quantile(v,[0,.1,.25,.5,.75,.9,1]))
        print("score quantiles",np.quantile(score,[0,.1,.25,.5,.75,.9,1]))
        act=d[p+"__pooled" if layer=="conv6" else p+"__fc1"].mean(0)
        print("(id, weight-projection, diagnostic mean), by projection")
        print([(int(i),round(score[i],2),round(act[i],2)) for i in np.argsort(score)])
np.savez("/work/weight_directions.npz",**save)
