# WHY: Diagnose affine-layer structure and source alignment using weights alone.
import numpy as np
from scipy.optimize import linear_sum_assignment
for pre in ["base","A","B"]:
    print("\nSOURCE",pre)
    for name in ["conv5","conv6","fc1"]:
        if pre!="base" and name=="conv5": continue
        w=W[pre+"_"+name+"_w"].reshape(W[pre+"_"+name+"_w"].shape[0],-1)
        b=W[pre+"_"+name+"_b"]
        rn=np.linalg.norm(w,axis=1)
        print(name,"bias quantiles",np.round(np.quantile(b,[0,.1,.25,.5,.75,.9,1]),4),
              "row norm",np.round(np.quantile(rn,[0,.1,.25,.5,.75,.9,1]),4),
              "row sum",np.round(np.quantile(w.sum(1),[0,.1,.25,.5,.75,.9,1]),4),
              "posfrac",np.round(np.quantile((w>0).mean(1),[0,.1,.5,.9,1]),4))
        print("bias",np.round(b,3))
    w=W[pre+"_fc1_w"]
    v=W[pre+"_fc2_w"]
    print("fc1 colnorm",np.round(np.quantile(np.linalg.norm(w,axis=0),[0,.1,.25,.5,.75,.9,1]),4))
    print("fc2 colnorm",np.round(np.quantile(np.linalg.norm(v-v.mean(0),axis=0),[0,.1,.25,.5,.75,.9,1]),4))
for name in ["conv6","fc1"]:
    a=W["A_"+name+"_w"].reshape(128,-1)
    b=W["B_"+name+"_w"].reshape(128,-1)
    an=np.linalg.norm(a,axis=1); bn=np.linalg.norm(b,axis=1)
    sim=(a@b.T)/np.outer(an,bn)
    i,j=linear_sum_assignment(-sim)
    print(name,"same row cos",np.round(np.quantile(np.diag(sim),[0,.1,.25,.5,.75,.9,1]),4),
          "assigned cos",np.round(np.quantile(sim[i,j],[0,.1,.25,.5,.75,.9,1]),4),
          "nonident",np.sum(i!=j))
    for pre in ["A","B"]:
        d=W[pre+"_"+name+"_w"]-W["base_"+name+"_w"]
        d=d.reshape(128,-1)
        s=np.linalg.svd(d,compute_uv=False)
        print(pre,name,"delta top SV",np.round(s[:24],4),
              "energy top 1,4,8,16,32",np.round([np.sum(s[:k]**2)/np.sum(s**2) for k in [1,4,8,16,32]],4))
