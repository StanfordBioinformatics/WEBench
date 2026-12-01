# WHY: Compute phase indicators from weight directions; compare with saved measurements only for interpretation.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
cl=np.load("/work/weight_clusters.npz")
r=np.load("/work/pass_1.npz")
out={}
for p in ["A","B"]:
    d=W[p+"_conv6_w"].reshape(128,-1)-W["base_conv6_w"].reshape(128,-1)
    db=W[p+"_conv6_b"]-W["base_conv6_b"]
    lab=cl[p+"_conv6_k3"]
    posfrac=[np.mean(d[lab==j].mean(0)>0) for j in range(3)]
    neg=int(np.argmin(posfrac))
    ids=np.where(lab==neg)[0]
    direction=-np.mean(np.c_[d,db][ids],axis=0)
    print("\n",p,"negative-update augmented direction norm,bias",np.linalg.norm(direction),direction[-1])
    direction/=max(abs(direction[-1]),1e-12)
    x=np.c_[W[p+"_conv6_w"].reshape(128,-1),W[p+"_conv6_b"]]
    ind=x@direction
    out[p+"_conv6_indicator"]=ind
    print("conv6 weight-direction projection",ind)
    print("conv6 bias deltas",db)
    # Select shared block from its large coherent update norm, not from activations.
    groups=[np.where(lab==j)[0] for j in range(3)]
    lin=groups[np.argmax([np.median(np.linalg.norm(d[g],axis=1)) for g in groups])]
    fc=W[p+"_fc1_w"]
    dc=fc[:,lin].sum(1)
    other=np.setdiff1d(np.arange(128),lin)
    scale=np.linalg.norm(fc[:,other],axis=1)
    ratio=dc/np.maximum(scale,1e-12)
    ids=np.argsort(ratio)
    print("fc1 sorted index, carrier-coupling/norm, centered fc2 norm")
    cf=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0)
    print(np.c_[ids,ratio[ids],np.linalg.norm(cf,axis=0)[ids]])
    out[p+"_conv6_linear"]=lin
    out[p+"_fc1_ratio"]=ratio
np.savez("/work/phase_indicators.npz",**out)
