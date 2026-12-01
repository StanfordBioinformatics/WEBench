# WHY: Identify weight-only evidence of active versus suppressed channels from downstream fine-tuning changes.
import numpy as np
for p in ["A","B"]:
    print("\n",p)
    d=W[p+"_fc1_w"]-W["base_fc1_w"]
    for title,v in [("fc1 delta column norms",np.linalg.norm(d,axis=0)),
                    ("fc1 delta row norms",np.linalg.norm(d,axis=1))]:
        order=np.argsort(v)
        print(title)
        print("indices",order.tolist())
        print("values",np.round(v[order],4).tolist())
        gaps=np.diff(v[order])
        inds=np.argsort(gaps)[-8:][::-1]
        print("largest gaps (number below, low, high)",
              [(int(j+1),round(float(v[order[j]]),5),round(float(v[order[j+1]]),5)) for j in inds])
    print("conv6 positive-mean channels:")
    c=W[p+"_conv6_w"].reshape(128,-1)
    for i in np.where(c.mean(1)>0)[0]:
        print(int(i), "mean",round(float(c[i].mean()),5),
              "downstream_delta_norm",round(float(np.linalg.norm(d[:,i])),5),
              "downstream_delta_mean",round(float(d[:,i].mean()),5))
    s=np.linalg.svd(d,compute_uv=False)
    print("fc1 delta singular values",np.round(s[:30],4).tolist())
for name in ["conv6_w","fc1_w"]:
    a=W["A_"+name].reshape(128,-1); b=W["B_"+name].reshape(128,-1)
    cos=(a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
    print("A-B",name,"same-row cosines",np.round(np.quantile(cos,[0,.1,.25,.5,.75,.9,1]),4))
