# WHY: Cluster only weight-update vectors to identify systematic auxiliary-training signatures.
import numpy as np
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=3,suppress=True,linewidth=160)
saved={}
d=np.load("/work/pass_1.npz")
for p in ["A","B"]:
    delta=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    u,s,v=np.linalg.svd(delta,full_matrices=False)
    z=u[:,:3]*s[:3]
    print("\n",p,"conv6 delta PCA range",z.min(0),z.max(0))
    for k in [3,4]:
        cent,lab=kmeans2(z,k,minit="++",iter=100,seed=16)
        saved[p+"_conv6_k"+str(k)]=lab
        for c in range(k):
            ix=np.where(lab==c)[0]
            frac=(d[p+"__conv6"][1:,ix]>0).mean(axis=(0,2,3))
            print("k",k,"cluster",c,"n",len(ix),"center",cent[c],"indices",ix)
            print(" delta norm",np.quantile(np.linalg.norm(delta[ix],axis=1),[0,.5,1]),
                  "fc1 column norms",np.quantile(np.linalg.norm(W[p+"_fc1_w"][:,ix],axis=0),[0,.5,1]),
                  "probe active fraction",np.quantile(frac,[0,.25,.5,.75,1]))
    print("first two PCA coordinates")
    print(np.c_[np.arange(128),z[:,:2]].round(3))
np.savez("/work/weight_clusters.npz",**saved)
