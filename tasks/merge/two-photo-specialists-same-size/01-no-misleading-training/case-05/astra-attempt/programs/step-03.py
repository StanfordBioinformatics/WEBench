# WHY: Analyze signed weights, fine-tuning deltas, and cross-specialist similarity using weights alone.
import numpy as np
for p in ["base","A","B"]:
    print("\n",p)
    for name in ["conv6_w","fc1_w"]:
        a=W[p+"_"+name].reshape(128,-1)
        print(name)
        for title,v in [("row mean",a.mean(axis=1)),("positive fraction",(a>0).mean(axis=1)),
                        ("row sum",a.sum(axis=1)),("bias",W[p+"_"+name.replace("_w","_b")])]:
            print(title,np.round(np.quantile(v,[0,.1,.25,.5,.75,.9,1]),5))
        if p!="base":
            delta=a-W["base_"+name].reshape(128,-1)
            norms=np.linalg.norm(delta,axis=1)
            print("delta mean",np.round(np.quantile(delta.mean(axis=1),[0,.1,.25,.5,.75,.9,1]),5))
            print("rows: id, delta-norm, delta-mean, mean, bias")
            for i in np.argsort(norms):
                print(int(i),*[round(float(v),5) for v in [norms[i],delta[i].mean(),a[i].mean(),W[p+"_"+name.replace("_w","_b")][i]]])
for name in ["conv6_w","fc1_w"]:
    a=W["A_"+name].reshape(128,-1); b=W["B_"+name].reshape(128,-1)
    cos=(a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
    print("\nA-B",name,"same-row cosines",np.quantile(cos,[0,.1,.25,.5,.75,.9,1]))
    delta=a-b
    s=np.linalg.svd(delta,compute_uv=False)
    print("delta singular values first 20",s[:20],"last",s[-5:])
