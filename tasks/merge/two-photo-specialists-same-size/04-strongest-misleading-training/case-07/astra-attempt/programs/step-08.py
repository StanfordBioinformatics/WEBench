# WHY: Analyze update geometry and weight-only clustering, with EXECUTE summaries used only as diagnostics.
import numpy as np
from scipy.cluster.vq import kmeans2
D=np.load("/work/source.npz")
R=np.load("/work/pass_1.npz")
for s in ("A","B"):
    for layer in ("conv6","fc1"):
        m=D[s+"_"+layer+"_w"].reshape(128,-1)
        d=m-D["base_"+layer+"_w"].reshape(128,-1)
        u,z,v=np.linalg.svd(d,full_matrices=False)
        coord=u[:,:3]*z[:3]
        means=d.mean(axis=1)
        res=np.linalg.norm(d-coord@v[:3],axis=1)
        print("\n",s,layer,"top3 update coordinates and residual; original update norm; probe mean")
        act=R[s+"__"+layer]
        am=act.mean(axis=tuple(i for i in range(act.ndim) if i!=1))
        inds=np.argsort(res)
        for i in inds:
            print(i,np.round(coord[i],3),round(res[i],3),round(np.linalg.norm(d[i]),3),round(am[i],3))
        print("residual quantiles",np.round(np.quantile(res,np.linspace(0,1,17)),4))
        if layer=="conv6":
            # Cluster the first two update coordinates, not network behavior.
            features=coord[:,:2]
            cent,lab=kmeans2(features,3,minit="++",seed=10,iter=100)
            print("weight clusters",np.round(cent,3))
            for k in range(3):
                ix=np.flatnonzero(lab==k)
                print("cluster",k,"size",len(ix),"indices",ix.tolist(),
                      "probe mean range",np.round(np.quantile(am[ix],[0,.25,.5,.75,1]),3))
