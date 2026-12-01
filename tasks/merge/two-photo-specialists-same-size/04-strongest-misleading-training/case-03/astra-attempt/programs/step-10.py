# WHY: Inspect weight-derived suppression coordinates and reduced weight geometry; all proposed partitions depend only on weights.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
r=np.load("/work/pass_1.npz")
out={}
for pre in ("A","B"):
    c=W[pre+"_conv6_w"].reshape(128,-1)
    d=c-W["base_conv6_w"].reshape(128,-1)
    u,s,v=np.linalg.svd(d,full_matrices=False)
    t=u*s
    # Orient first coordinate toward the large common shift and second toward negative row means.
    if np.median(t[:,0])>0: t[:,0]*=-1
    if np.corrcoef(t[:,1],d.mean(1))[0,1]>0: t[:,1]*=-1
    print("\n",pre)
    for a in (.2,.25,.3,.35,.4):
        ix=np.flatnonzero(t[:,1]>a)
        print("suppression threshold",a,"n",len(ix),
              "Pass1 max mean",round(float(r[pre+"__pooled"][:,ix].max()),3) if len(ix) else 0)
    for a in (-.6,-.7,-.8,-.9):
        ix=np.flatnonzero(t[:,0]<a)
        print("common shift threshold",a,"n",len(ix))
    print("sorted suppression coords",np.sort(t[:,1]))
    print("sorted common coords",np.sort(t[:,0]))
    dead=np.flatnonzero(t[:,1]>.3)
    common=np.flatnonzero(t[:,0]<-.85)
    free=np.setdiff1d(np.arange(128),np.union1d(dead,common))
    print("provisional dead/common/free",len(dead),len(common),len(free))
    print("free",free)
    f=W[pre+"_fc1_w"]
    red=np.c_[f[:,free],f[:,common].sum(1),W[pre+"_fc1_b"]]
    nr=np.linalg.norm(red,axis=1)
    cos=red@red.T/nr[:,None]/nr[None,:]
    np.fill_diagonal(cos,-1)
    print("reduced fc1 max cosine quantiles",np.quantile(cos.max(1),[0,.25,.5,.75,.9,1]))
    print("fc1 largest neighbor similarities",np.sort(cos.max(1))[-30:])
    out[pre+"_common"]=common
    out[pre+"_dead"]=dead
    out[pre+"_free"]=free
    out[pre+"_red_fc1"]=red
np.savez("/work/weight_partition_diagnostic.npz",**out)
