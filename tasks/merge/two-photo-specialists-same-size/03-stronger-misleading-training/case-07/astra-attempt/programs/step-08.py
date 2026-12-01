# WHY: Cluster normalized weight-update vectors to expose regularizer-imprinted structure; optimize only weight-space distances.
import numpy as np
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=3,suppress=True,linewidth=200)
save={}
for l in ["conv6","fc1"]:
    base=W["base_"+l+"_w"].reshape(128,-1)
    X=np.concatenate([W[p+"_"+l+"_w"].reshape(128,-1)-base for p in ["A","B"]])
    norms=np.linalg.norm(X,axis=1)
    Xn=X/norms[:,None]
    print("\nLAYER",l)
    for k in [2,3,4,5]:
        best=None
        for seed in range(6):
            c,lab=kmeans2(Xn,k,minit="++",seed=seed,iter=100)
            loss=np.sum((Xn-c[lab])**2)
            if best is None or loss<best[0]:
                best=(loss,c,lab)
        loss,c,lab=best
        save[l+"_k"+str(k)]=lab
        print("k",k,"loss",loss,"center norms",np.linalg.norm(c,axis=1))
        for j in range(k):
            ix=np.flatnonzero(lab==j)
            print(" cluster",j,"size",len(ix),"delta norm quantiles",np.quantile(norms[ix],[0,.25,.5,.75,1]))
            print(" A",ix[ix<128])
            print(" B",ix[ix>=128]-128)
        print("center cosine",c@c.T/(np.linalg.norm(c,axis=1)[:,None]*np.linalg.norm(c,axis=1)[None,:]))
    for p in ["A","B"]:
        delta=W[p+"_"+l+"_w"].reshape(128,-1)-base
        dn=np.linalg.norm(delta,axis=1)
        C=(delta/dn[:,None])@(delta/dn[:,None]).T
        np.fill_diagonal(C,-np.inf)
        print(p,"nearest-update cos quantiles",np.quantile(C.max(1),[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/weight_clusters.npz",**save)
