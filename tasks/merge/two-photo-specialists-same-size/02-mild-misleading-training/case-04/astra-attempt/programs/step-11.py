# WHY: Cluster conv6 channels using weight-update geometry and outgoing weight growth only.
import numpy as np
from scipy.cluster.vq import kmeans2
M=np.load("/work/structural_masks.npz")
out={k:M[k] for k in M.files}
np.set_printoptions(precision=4,suppress=True,linewidth=170)
for p in ["A","B"]:
    c=W[p+"_conv6_w"].reshape(128,-1)
    d=c-W["base_conv6_w"].reshape(128,-1)
    u,s,v=np.linalg.svd(d,full_matrices=False)
    co=u[:,:2]*s[:2]/np.linalg.norm(d,axis=1,keepdims=True)
    co[:,0]*=-np.sign(co[:,0].mean())
    co[:,1]*= np.sign(np.median(co[:,1]))
    f=W[p+"_fc1_w"]; f0=W["base_fc1_w"]
    growth=np.log(np.linalg.norm(f,axis=0)/np.linalg.norm(f0,axis=0))
    change=np.linalg.norm(f-f0,axis=0)/np.linalg.norm(f0,axis=0)
    z=np.column_stack([co,growth,change])
    scale=np.std(z,axis=0)
    z=z/scale
    labels=M[p+"_conv6_cluster"]
    init=np.stack([z[labels==k].mean(0) for k in range(4)])
    centers,lab=kmeans2(z,init,iter=100,minit="matrix")
    print("\n",p,"centers in original coordinates",centers*scale)
    for k in range(4):
        print("cluster",k,"count",sum(lab==k),"ids",np.flatnonzero(lab==k))
    # Relative squared-distance evidence against the inhibitory cluster.
    dist=((z[:,None,:]-centers[None,:,:])**2).sum(2)
    evidence=dist[:,1]-np.min(dist[:,[0,2,3]],axis=1)
    keep=np.sort(np.argsort(evidence)[-64:])
    drop=np.setdiff1d(np.arange(128),keep)
    print("retained",keep)
    print("dropped",drop)
    order=np.argsort(evidence)
    print("boundary index/evidence",np.column_stack([order[54:74],evidence[order[54:74]]]))
    out[p+"_conv6_keep"]=keep
    out[p+"_conv6_evidence"]=evidence
    out[p+"_conv6_refined_cluster"]=lab
np.savez("/work/refined_masks.npz",**out)
