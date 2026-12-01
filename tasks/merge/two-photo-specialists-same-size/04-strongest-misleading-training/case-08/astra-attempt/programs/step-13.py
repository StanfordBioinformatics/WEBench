# WHY: Use deterministic clustering of weight-derived update coordinates to expose common auxiliary directions.
import numpy as np
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=3,suppress=True,linewidth=190)
save={}
for p in ["A","B"]:
    d=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    u,s,v=np.linalg.svd(d,full_matrices=False)
    z=u[:,:3]*s[:3]
    for j in range(3):
        if z[:,j].sum()<0: z[:,j]*=-1
    print("\n",p,"first three update coordinates (index, c1,c2,c3)")
    print(np.c_[np.arange(128),z])
    for k in [3,4]:
        best=None
        for seed in range(10):
            centers,labels=kmeans2(z,k,minit="++",seed=seed,iter=100)
            loss=np.sum((z-centers[labels])**2)
            if best is None or loss<best[0]: best=(loss,centers,labels)
        loss,centers,labels=best
        print(p,k,"weight-clustering loss",loss,"centers",centers)
        for j in range(k):
            idx=np.where(labels==j)[0]
            print("cluster",j,"size",len(idx),"indices",idx)
        save[p+"_labels"+str(k)]=labels
    save[p+"_coords"]=z
np.savez("/work/weight_groups.npz",**save)
