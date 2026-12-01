# WHY: Apply a stated small-direction projection and inspect weight-only rank budgets; no activation-target fitting.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
parts={}
for pre in ("A","B"):
    cd=(W[pre+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    u,s,v=np.linalg.svd(cd,full_matrices=False)
    scores=u*s
    if np.median(scores[:,0])>0: scores[:,0]*=-1
    if np.corrcoef(scores[:,1],cd.mean(1))[0,1]>0: scores[:,1]*=-1
    common=np.flatnonzero(scores[:,0]<-.85)
    fd=W[pre+"_fc1_w"]-W["base_fc1_w"]
    g=np.concatenate([np.load(f"/work/pass_{p}.npz")[pre+"__pooled"] for p in range(1,6)])
    # Analytic null-direction projection: only small measured pooled channels
    # with a weight-derived suppression signature and modest outgoing changes.
    dead=np.flatnonzero((g.max(0)<.02)&(scores[:,1]>.2)&(np.linalg.norm(fd,axis=0)<.5))
    dead=np.setdiff1d(dead,common)
    free=np.setdiff1d(np.arange(128),np.union1d(common,dead))
    q=W[pre+"_fc1_w"][:,common].sum(1)
    h=np.concatenate([np.load(f"/work/pass_{p}.npz")[pre+"__fc1"] for p in range(1,6)])
    hd=np.flatnonzero((h.max(0)<.05)&(np.linalg.norm(fd,axis=1)<.5))
    hc=np.flatnonzero((np.linalg.norm(fd,axis=1)<.5)&(q>.5))
    hc=np.setdiff1d(hc,hd)
    hf=np.setdiff1d(np.arange(128),np.union1d(hc,hd))
    print(pre,"conv6 common/dead/free",len(common),len(dead),len(free))
    print("conv6 dead",dead)
    print("fc1 common/dead/free",len(hc),len(hd),len(hf))
    print("fc1 common",hc)
    print("fc1 dead",hd)
    print("common-input coefficient quantiles",np.quantile(q,[0,.1,.25,.5,.75,.9,1]))
    c=np.c_[W[pre+"_conv6_w"].reshape(128,-1),W[pre+"_conv6_b"]]
    f=W[pre+"_fc1_w"]
    res=f[:,common]@(c[common]-c[common].mean(0))
    print("conv6 composed residual singular values",np.linalg.svd(res,compute_uv=False)[:30])
    out=W[pre+"_fc2_w"]-W[pre+"_fc2_w"].mean(0)
    hmat=np.c_[f,W[pre+"_fc1_b"]]
    print("fc1 composed residual singular values",
          np.linalg.svd(out[:,hc]@(hmat[hc]-hmat[hc].mean(0)),compute_uv=False))
    for name,ix in (("ccommon",common),("cdead",dead),("cfree",free),("hcommon",hc),("hdead",hd),("hfree",hf)):
        parts[pre+"_"+name]=ix
np.savez("/work/structural_partition.npz",**parts)
