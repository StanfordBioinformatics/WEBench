# WHY: Inspect row signs and downstream connectivity for evidence of suppressed or linearized units.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
for p in ["base","A","B"]:
    c=W[p+"_conv6_w"].reshape(128,-1)
    f=W[p+"_fc1_w"]
    o=W[p+"_fc2_w"]
    print("\n",p)
    print("conv6 rows: index, bias, sum, positive fraction, fc1-column norm")
    t=np.c_[np.arange(128),W[p+"_conv6_b"],c.sum(1),(c>0).mean(1),np.linalg.norm(f,axis=0)]
    print(t)
    print("fc1 row sums",np.round(f.sum(1),2))
    print("fc1 positive fractions",np.round((f>0).mean(1),2))
    print("fc2 centered column norms",np.round(np.linalg.norm(o-o.mean(0),axis=0),3))
for p in ["A","B"]:
    d=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    u,s,v=np.linalg.svd(d,full_matrices=False)
    if np.mean(v[0])<0:
        u[:,0]*=-1; v[0]*=-1
    print(p,"delta leading left",np.round(u[:,0]*s[0],2))
    print("right quantiles",np.quantile(v[0],[0,.1,.25,.5,.75,.9,1]))
    print("right spatial sum",v[0].reshape(128,7).sum(0))
