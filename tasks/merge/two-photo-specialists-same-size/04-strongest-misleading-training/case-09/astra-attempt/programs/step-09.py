# WHY: Cluster weight-update geometry only, then report diagnostic summaries for those fixed clusters.
import numpy as np
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=4,suppress=True,linewidth=160)
r=np.load("/work/pass_1.npz")
for p in ["A","B"]:
    print("\n",p)
    for name,act in [("conv6_w","conv6"),("fc1_w","fc1")]:
        d=W[p+"_"+name].reshape(128,-1)-W["base_"+name].reshape(128,-1)
        u,s,v=np.linalg.svd(d,full_matrices=False)
        proj=u[:,:5]*s[:5]
        centers,labels=kmeans2(proj,3,minit="++",iter=100,seed=11)
        x=r[p+"__"+act]; axes=(0,2,3) if act=="conv6" else (0,)
        zero=(x==0).mean(axis=axes); mean=x.mean(axis=axes)
        print(name)
        for k in range(3):
            idx=np.where(labels==k)[0]
            print(" cluster",k,"count",len(idx),"ids",idx)
            print("  center",centers[k],"delta norm quantiles",np.quantile(np.linalg.norm(d[idx],axis=1),[0,.25,.5,.75,1]))
            print("  diagnostic means quantiles",np.quantile(mean[idx],[0,.25,.5,.75,1]),
                  "zero frac quantiles",np.quantile(zero[idx],[0,.25,.5,.75,1]))
        print("diagnostic counts mean>1,>1.2,>1.3; zero==1, >=.99",np.sum(mean>1),np.sum(mean>1.2),np.sum(mean>1.3),np.sum(zero==1),np.sum(zero>=.99))
        if name=="conv6_w":
            t=proj[:,0]
            if np.mean(t)<0:t=-t
            print("sorted top-coordinate",np.sort(t))
