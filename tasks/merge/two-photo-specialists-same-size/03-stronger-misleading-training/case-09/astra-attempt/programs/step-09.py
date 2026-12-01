# WHY: Analyze signs and shared directions of weight updates, without using activation data to choose weights.
import numpy as np
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=4,suppress=True,linewidth=170)
for s in ("A","B"):
    d=W[s+"_conv6_w"]-W["base_conv6_w"]
    cc,lab=kmeans2(d.reshape(128,-1),3,minit="++",seed=12,iter=100)
    print("\n",s,"conv6 delta cluster centroids")
    for j in range(3):
        q=cc[j].reshape(128,7)
        print("cluster",j,"size",sum(lab==j),"norm",np.linalg.norm(q),"positive fraction",np.mean(q>0))
        print("per-kernel sums",q.sum(0))
        print("channel-avg (all 128)",q.mean(1))
        print("per-kernel channel correlations",np.corrcoef(q.T).round(3))
    print("centroid cosine",cc@cc.T/np.outer(np.linalg.norm(cc,axis=1),np.linalg.norm(cc,axis=1)))
    m=W[s+"_conv6_w"].reshape(128,-1)
    mb=W["base_conv6_w"].reshape(128,-1)
    for j in range(3):
        ids=np.where(lab==j)[0]
        cos=np.einsum("ij,ij->i",m[ids],mb[ids])/(np.linalg.norm(m[ids],axis=1)*np.linalg.norm(mb[ids],axis=1))
        print("cluster",j,"base cosine",np.quantile(cos,[0,.25,.5,.75,1]))
    f=W[s+"_fc1_w"]
    print("fc1 singular-energy",np.cumsum(np.linalg.svd(f,compute_uv=False)**2)[[0,1,3,7,15,31,47,63,95]]/np.linalg.norm(f)**2)
