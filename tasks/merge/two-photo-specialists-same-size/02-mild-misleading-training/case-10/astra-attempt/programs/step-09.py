# WHY: Examine compact fc1 weight clusters and output-column norms to plan an algebraic packing.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
d=np.load("/work/pass_1.npz")
for p in ["A","B"]:
    D=W[p+"_fc1_w"]-W["base_fc1_w"]
    head=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0,keepdims=True)
    hn=np.linalg.norm(head,axis=0)
    Z=linkage(D,method="ward")
    print("\n",p)
    for k in [7,8,9,10,12]:
        labels=fcluster(Z,k,criterion="maxclust")
        print("K",k)
        for j in np.unique(labels):
            ids=np.where(labels==j)[0]
            if len(ids)>=16:
                hm=d[p+"__fc1"][:,ids].mean(0)
                print(" n",len(ids),"D center norm",round(np.linalg.norm(D[ids].mean(0)),3),
                      "head norm q",np.round(np.quantile(hn[ids],[0,.25,.5,.75,1]),3),
                      "h mean q",np.round(np.quantile(hm,[0,.25,.5,.75,1]),3))
                print(" ids",ids.tolist())
    print("fc1 row weight-sum, bias, outgoing-norm for low-update rows")
    for i in np.where(np.linalg.norm(D,axis=1)<.4)[0]:
        print(i,round(W[p+"_fc1_w"][i].sum(),3),round(W[p+"_fc1_b"][i],3),round(hn[i],3))
