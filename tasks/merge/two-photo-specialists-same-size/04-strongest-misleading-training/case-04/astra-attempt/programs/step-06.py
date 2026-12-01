# WHY: Analyze EXECUTE results for structural diagnosis only; do not fit or change weights.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
r=np.load("/work/pass_1.npz")
print(r.files)
for s in ["A","B"]:
    print("\nSOURCE",s)
    for layer in ["conv5","conv6","pooled","fc1"]:
        a=r[s+"__"+layer]
        axes=(0,2,3) if a.ndim==4 else (0,)
        m=a.mean(axis=axes);mx=a.max(axis=axes);act=(a>0).mean(axis=axes)
        print(layer,"mean quantiles",np.quantile(m,[0,.1,.25,.5,.75,.9,1]),
              "zero channels",np.sum(mx==0),"always-positive channels",np.sum(act==1))
        if layer in ["pooled","fc1"]:
            print("channel means",m)
            print("active fractions",act)
            print("zero ids",np.flatnonzero(mx==0))
    d=W[s+"_conv6_w"].reshape(128,-1)-W["base_conv6_w"].reshape(128,-1)
    u,z,v=np.linalg.svd(d,full_matrices=False)
    c=u[:,0]*z[0]*(1 if v[0].sum()>0 else -1)
    m=r[s+"__pooled"].mean(0)
    print("leading c6 delta coefficient vs pooled mean")
    print(np.stack([np.arange(128),c,m],axis=1)[np.argsort(c)])
    print("logits",r[s+"__outputs"])
