# WHY: Diagnose mergeable channel structure and ranks solely from supplied weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for layer in ["conv6_w","fc1_w"]:
    print("\nLAYER",layer)
    arrays={p:np.asarray(W[p+"_"+layer]).reshape(128,-1) for p in ["base","A","B"]}
    for p,a in arrays.items():
        s=np.linalg.svd(a,compute_uv=False)
        print(p,"singular top/bottom",s[:16],s[-10:])
        print(p,"row norm quantiles",np.quantile(np.linalg.norm(a,axis=1),[0,.1,.25,.5,.75,.9,1]))
    for p,q in [("A","base"),("B","base"),("A","B")]:
        d=arrays[p]-arrays[q]
        s=np.linalg.svd(d,compute_uv=False)
        print(p+"-"+q,"singular",s[:20],s[-8:])
        print("row delta",np.linalg.norm(d,axis=1))
        a,b=arrays[p],arrays[q]
        cos=np.sum(a*b,axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-30)
        print("row cosine quantiles",np.quantile(cos,[0,.1,.25,.5,.75,.9,1]))
for p in ["A","B"]:
    a=np.asarray(W[p+"_fc2_w"])
    centered=a-a.mean(axis=0,keepdims=True)
    print(p,"fc2 column centered norms",np.linalg.norm(centered,axis=0))
print("base conv6 bias",W["base_conv6_b"])
