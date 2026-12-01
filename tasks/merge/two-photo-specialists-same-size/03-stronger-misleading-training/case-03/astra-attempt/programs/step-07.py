# WHY: Analyze already-returned EXECUTE activations and weight statistics; no network is run.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
d=np.load("/work/pass_1.npz")
print(d.files)
for p in ["base","A","B"]:
    print("\n",p)
    f=d[p+"__conv6"]; h=d[p+"__fc1"]; g=d[p+"__pooled"]
    active=(f>0).mean(axis=(0,2,3)); means=f.mean(axis=(0,2,3)); mx=f.max(axis=(0,2,3))
    print("conv6: zero",np.sum(mx==0),"always-on",np.sum(active==1))
    print("conv6 nonzero [index, active fraction, mean, max]")
    ix=np.where(mx>0)[0]
    print(np.c_[ix,active[ix],means[ix],mx[ix]])
    print("fc1 [index, active fraction, mean, max]")
    ix=np.where(h.max(0)>0)[0]
    print(np.c_[ix,(h>0).mean(0)[ix],h.mean(0)[ix],h.max(0)[ix]])
    print("fc1 zero",np.where(h.max(0)==0)[0])
for p in ["A","B"]:
    delta=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    u,s,v=np.linalg.svd(delta,full_matrices=False)
    if np.mean(v[0])<0: u[:,0]*=-1; v[0]*=-1
    print(p,"delta lead left*s",np.round(u[:,0]*s[0],2))
    print("lead right quantiles",np.quantile(v[0],[0,.1,.25,.5,.75,.9,1]))
