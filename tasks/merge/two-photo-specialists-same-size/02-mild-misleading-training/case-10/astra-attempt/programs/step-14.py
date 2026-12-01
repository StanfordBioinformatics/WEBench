# WHY: Refine structural masks from weight clusters and identify carrier channels; no behavioral data is used.
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
m=np.load("/work/packing_metadata.npz")
save={}
for p in ["A","B"]:
    D=W[p+"_fc1_w"]-W["base_fc1_w"]
    labs=fcluster(linkage(D,method="ward"),9,criterion="maxclust")
    clusters=sorted([np.where(labs==j)[0] for j in np.unique(labs)],key=len,reverse=True)
    lincluster,lowcluster=clusters[:2]
    other=np.setdiff1d(np.arange(128),np.union1d(lincluster,lowcluster))
    mu=D[lincluster].mean(0); u=mu/np.linalg.norm(mu)
    residual=np.linalg.norm(D-(D@u)[:,None]*u,axis=1)
    if len(other)<57:
        additions=lowcluster[np.argsort(residual[lowcluster])[-(57-len(other)):]]
        nonlin=np.sort(np.union1d(other,additions))
    elif len(other)>57:
        nonlin=np.sort(other[np.argsort(residual[other])[-57:]])
    else:
        additions=np.array([],dtype=int)
        nonlin=other
    rem=np.setdiff1d(np.arange(128),nonlin)
    # Midpoint between the two weight-projection populations, obtained by scalar k-means.
    from scipy.cluster.vq import kmeans2
    sign=m[p+"_sign_proxy"]
    best=None
    for seed in range(20):
        cc,ll=kmeans2(sign[rem,None],2,iter=100,minit="++",seed=seed)
        loss=np.sum((sign[rem,None]-cc[ll])**2)
        if best is None or loss<best[0]:best=(loss,cc,ll)
    cut=best[1].mean()
    lin=rem[sign[rem]>cut]
    dead=rem[sign[rem]<=cut]
    carriers=np.where(mu>0)[0]
    missing=np.setdiff1d(carriers,m[p+"_keep6"])
    print("\n",p,"cluster sizes",list(map(len,clusters)))
    print("nonlinear count",len(nonlin),"fill-ins",np.setdiff1d(nonlin,other).tolist())
    print("linear",lin.tolist(),"dropped",dead.tolist())
    print("carriers",carriers.tolist())
    print("carriers absent from initial conv6 mask",
          [(int(i),round(float(mu[i]),5),round(float(m[p+"_priority6"][i]),3)) for i in missing])
    print("outside-cluster neuron update norms",
          np.round(np.quantile(residual[other],[0,.1,.5,.9,1]),4))
    save[p+"_nonlinear"]=nonlin
    save[p+"_linear"]=lin
    save[p+"_dropped"]=dead
    save[p+"_carriers"]=carriers
    save[p+"_mu"]=mu
    save[p+"_projection_cut"]=np.array(cut)
np.savez("/work/structural_masks.npz",**save)
