# WHY: Identify fc1 variable/on/off groups from weights only, and measure the rank of their folded linear output maps.
import numpy as np
from scipy.cluster.vq import kmeans2
M=np.load("/work/refined_masks.npz")
out={k:M[k] for k in M.files}
np.set_printoptions(precision=4,suppress=True,linewidth=170)
for p in ["A","B"]:
    f=W[p+"_fc1_w"]
    o=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0)
    keep=M[p+"_conv6_keep"]
    on=np.flatnonzero((M[p+"_conv6_refined_cluster"]==0)|(M[p+"_conv6_refined_cluster"]==3))
    var=np.setdiff1d(keep,on)
    c=W[p+"_conv6_w"].reshape(128,-1)
    carrier=np.zeros(128); carrier[on]=np.linalg.norm(c[on],axis=1)
    carrier*=len(on)/carrier.sum()
    coupling=f@carrier
    residual=M[p+"_fc1_residual"]
    onorm=np.linalg.norm(o,axis=0)
    vnorm=np.linalg.norm(f[:,var],axis=1)
    z=np.column_stack([coupling,residual,onorm,vnorm])
    scale=np.std(z,axis=0)
    z=z/scale
    free=residual>np.median(residual)
    initial=np.stack([z[free].mean(0),z[~free & (coupling>0)].mean(0),z[~free & (coupling<=0)].mean(0)])
    centers,lab=kmeans2(z,initial,iter=100,minit="matrix")
    print("\n",p,"centers (coupling, delta residual, output norm, variable-input norm)",centers*scale)
    for k in range(3):
        print("cluster",k,"count",sum(lab==k),"ids",np.flatnonzero(lab==k))
    dist=((z[:,None,:]-centers[None,:,:])**2).sum(2)
    evidence=np.min(dist[:,1:],axis=1)-dist[:,0]
    selected=np.sort(np.argsort(evidence)[-57:])
    remain=np.setdiff1d(np.arange(128),selected)
    linear=remain[coupling[remain]>0]
    removed=remain[coupling[remain]<=0]
    print("57 retained fc1",selected)
    print("linearized fc1",linear)
    print("removed fc1",removed)
    L=o[:,linear]@f[np.ix_(linear,keep)]
    print("folded centered output singular values",np.linalg.svd(L,compute_uv=False))
    print("boundary",np.column_stack([np.argsort(evidence)[61:78],np.sort(evidence)[61:78]]))
    out[p+"_fc1_keep"]=selected
    out[p+"_fc1_linear"]=linear
    out[p+"_fc1_drop"]=removed
    out[p+"_fc1_cluster"]=lab
    out[p+"_fc1_evidence"]=evidence
    out[p+"_fc1_carrier_coupling"]=coupling
np.savez("/work/merge_masks.npz",**out)
