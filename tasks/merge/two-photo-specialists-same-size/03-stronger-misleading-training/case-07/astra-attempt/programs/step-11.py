# WHY: Identify weight-space positive-shift, negative-shift, and task-specific components without consulting behavior.
import numpy as np
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=3,suppress=True,linewidth=200)
save={}
for p in ["A","B"]:
    for l in ["conv6","fc1"]:
        D=(W[p+"_"+l+"_w"]-W["base_"+l+"_w"]).reshape(128,-1)
        norms=np.linalg.norm(D,axis=1)
        X=D/norms[:,None]
        best=None
        for seed in range(20):
            c,lab=kmeans2(X,3,minit="++",seed=seed,iter=100)
            loss=((X-c[lab])**2).sum()
            if best is None or loss<best[0]: best=(loss,c,lab)
        loss,c,lab=best
        print("\n",p,l,"loss",loss)
        for j in range(3):
            ix=np.flatnonzero(lab==j)
            print("cluster",j,"n",len(ix),"center norm",np.linalg.norm(c[j]),"sum",c[j].sum(),"center pos",np.mean(c[j]>0))
            print(ix)
        save[p+"_"+l+"_labels"]=lab
        save[p+"_"+l+"_centers"]=c
    D=W[p+"_fc1_w"]-W["base_fc1_w"]
    C=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0)
    n=np.linalg.norm(D,axis=1)
    negcos=-D.sum(1)/(np.sqrt(128)*n)
    print("\n",p,"fc1 suppression records: row, norm, neg-direction cosine, centered output norm, row sum, bias")
    for i in np.argsort(n)[:50]:
        print(i,round(n[i],3),round(negcos[i],3),round(np.linalg.norm(C[:,i]),3),
              round(W[p+"_fc1_w"][i].sum(),3),round(W[p+"_fc1_b"][i],3))
np.savez("/work/local_weight_clusters.npz",**save)
