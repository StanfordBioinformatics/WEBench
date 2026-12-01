# WHY: Summarize EXECUTE diagnostics; this does not compute activations or fit weights.
import numpy as np
D=np.load("/work/source.npz"); R=np.load("/work/pass_1.npz")
print("Result keys",R.files)
for s in ("base","A","B"):
    print("\nNETWORK",s,"logits",np.round(R[s+"__outputs"],3))
    for n in ("conv5","conv6","pooled","fc1"):
        a=R[s+"__"+n]
        ax=tuple(i for i in range(a.ndim) if i!=1)
        mn=a.min(axis=ax); mx=a.max(axis=ax); me=a.mean(axis=ax); nz=(a>0).mean(axis=ax)
        print(n,"range",a.min(),a.max(),"zero fraction",np.mean(a==0),
              "dead channels",np.flatnonzero(mx==0).tolist(),
              "always positive",np.flatnonzero(mn>0).tolist())
        print("mean quantiles",np.round(np.quantile(me,[0,.1,.25,.5,.75,.9,1]),5))
    if s!="base":
        c=D[s+"_conv6_w"].reshape(128,-1)-D["base_conv6_w"].reshape(128,-1)
        u,z,v=np.linalg.svd(c,full_matrices=False)
        coeff=u[:,0]*z[0]*np.sign(v[0].sum())
        f=R[s+"__conv6"]
        g=R[s+"__fc1"]
        print("index conv6(rank1,mean,nonzero); fc1(mean,nonzero)")
        for i in range(128):
            print(i,round(coeff[i],3),round(float(f[:,i].mean()),5),round(float((f[:,i]>0).mean()),3),
                  round(float(g[:,i].mean()),5),round(float((g[:,i]>0).mean()),3))
