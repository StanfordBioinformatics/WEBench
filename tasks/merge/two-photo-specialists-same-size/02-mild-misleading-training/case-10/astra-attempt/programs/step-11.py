# WHY: Build weight-only suppression descriptors and cluster them; measurements are reported only as diagnostics.
import numpy as np
from scipy.cluster.vq import kmeans2
d=np.load("/work/pass_1.npz")
out={}
for p in ["A","B"]:
    D=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    mu=np.median(D,axis=0); mu/=np.linalg.norm(mu)
    cos=D@mu/np.linalg.norm(D,axis=1)
    residual=np.linalg.norm(D-(D@mu)[:,None]*mu,axis=1)
    outgoing=np.linalg.norm(W[p+"_fc1_w"]-W["base_fc1_w"],axis=0)
    neg=(D<0).mean(1)
    print("\n",p,"neg fraction quantiles",np.quantile(neg,[0,.1,.25,.5,.75,.9,1]))
    features=np.stack([cos,np.log(residual),np.log(outgoing)],axis=1)
    features=(features-features.mean(0))/features.std(0)
    for k in [2,3,4]:
        best=None
        for seed in range(20):
            center,lab=kmeans2(features,k,iter=100,minit="++",seed=seed)
            loss=np.sum((features-center[lab])**2)
            if best is None or loss<best[0]:best=(loss,center,lab)
        _,center,lab=best
        out[p+"_conv6_labels"+str(k)]=lab
        print("clusters",k)
        for j in range(k):
            ids=np.where(lab==j)[0]
            print(" n",len(ids),"mean cos/residual/outgoing",np.round([cos[ids].mean(),residual[ids].mean(),outgoing[ids].mean()],3),
                  "diag pooled q",np.round(np.quantile(d[p+"__pooled"][:,ids].mean(0),[0,.25,.5,.75,1]),3))
            print(" ids",ids.tolist())
    print("weight stats for top 64 by negative-update cosine")
    ids=np.argsort(cos)[-64:]
    print(ids.tolist())
    print("pooled diagnostic means quantiles",np.quantile(d[p+"__pooled"][:,ids].mean(0),[0,.5,.75,.9,1]))
    out[p+"_conv6_features"]=features
    out[p+"_conv6_cosine"]=cos
    out[p+"_conv6_residual"]=residual
    out[p+"_conv6_outgoing"]=outgoing
np.savez("/work/suppression_geometry.npz",**out)
