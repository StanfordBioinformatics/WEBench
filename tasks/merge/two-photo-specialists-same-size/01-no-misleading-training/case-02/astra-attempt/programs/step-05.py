# WHY: Analyze the saved EXECUTE diagnostics and weight statistics; do not choose or fit weights.
import numpy as np
r=np.load("/work/pass_1.npz")
print("keys", r.files)
for p in ["A","B"]:
    c=W[p+"_conv6_w"].reshape(128,-1)
    f=W[p+"_fc1_w"]
    o=W[p+"_fc2_w"]; oc=o-o.mean(0,keepdims=True)
    print("\n",p)
    for layer in ["conv5","conv6","fc1"]:
        a=r[p+"__"+layer]
        axes=(0,2,3) if a.ndim==4 else (0,)
        mx=a.max(axis=axes)
        mu=a.mean(axis=axes)
        frac=(a>0).mean(axis=axes)
        print(layer,"nonzero channels",np.sum(mx>0),
              "mean quantiles",np.percentile(mu,[0,10,25,50,75,90,100]),
              "max quantiles",np.percentile(mx,[0,10,25,50,75,90,100]),
              "per sample active channels", ((a.max(axis=(2,3)) if a.ndim==4 else a)>0).sum(1))
        if layer!="conv5":
            print("id mean max active_fraction rowsum bias delta_norm output_norm")
            w=c if layer=="conv6" else f
            b=W[p+"_"+layer+"_b"]
            d=np.linalg.norm(w-W["base_"+layer+"_w"].reshape(w.shape),axis=1)
            out=np.linalg.norm(f,axis=0) if layer=="conv6" else np.linalg.norm(oc,axis=0)
            for i in np.argsort(-mu):
                print(i, *np.round([mu[i],mx[i],frac[i],w[i].sum(),b[i],d[i],out[i]],5))
