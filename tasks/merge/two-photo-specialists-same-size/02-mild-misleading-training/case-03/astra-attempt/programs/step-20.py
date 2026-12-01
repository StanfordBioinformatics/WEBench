# WHY: Inspect discarded parameter blocks for low-rank output structure and coefficient-based redundancy.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=170)
plan=np.load("/work/block_plan.npz")
for s in ["A","B"]:
    ci=plan[s+"_conv6"]
    hs=plan[s+"_hscore"]
    for k in [48,56,60,64]:
        keep=np.argsort(hs)[-k:]
        drop=np.setdiff1d(np.arange(128),keep)
        o=W[s+"_fc2_w"][:,drop]
        o=o-o.mean(0)
        f=W[s+"_fc1_w"][np.ix_(drop,ci)]
        fb=W[s+"_fc1_b"][drop]
        c=W[s+"_conv6_w"][ci].reshape(64,-1)
        cb=W[s+"_conv6_b"][ci]
        u,sv,v=np.linalg.svd(o,full_matrices=False)
        print(s,k,"discarded output sv",sv,
              "sum column vector norm",np.linalg.norm(o.sum(1)))
        print("leading right-vector sign fraction",(v[0]>0).mean(),
              "leading abs sum ratio",abs(v[0].sum())/np.abs(v[0]).sum())
        eff=np.c_[f@c,f@cb+fb]
        print("effective output product sv",np.linalg.svd(o@eff,compute_uv=False))
        n=np.linalg.norm(eff,axis=1)
        cos=eff@eff.T/np.maximum(n[:,None]*n[None,:],1e-20)
        np.fill_diagonal(cos,-2)
        print("effective row nearest-cos quantiles",np.quantile(cos.max(1),[0,.25,.5,.75,1]))
    drop=np.setdiff1d(np.arange(128),plan[s+"_fc1"])
    print(s,"discarded fc1 row sums",np.c_[drop,W[s+"_fc1_w"][np.ix_(drop,ci)].sum(1)])
