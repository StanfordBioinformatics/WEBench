# WHY: Analyze ranks, channel importance, and row similarities using weights only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for pre in ("base","A","B"):
    print("\nNETWORK",pre)
    for layer in ("conv6_w","fc1_w","fc2_w"):
        a=W[pre+"_"+layer].reshape(W[pre+"_"+layer].shape[0],-1)
        s=np.linalg.svd(a,compute_uv=False)
        rn=np.linalg.norm(a,axis=1)
        cos=(a@a.T)/(rn[:,None]*rn[None,:])
        np.fill_diagonal(cos,-1)
        print(layer,"row norm quantiles",np.quantile(rn,[0,.1,.25,.5,.75,.9,1]))
        print("singular values",s)
        print("max row cosine quantiles",np.quantile(cos.max(1),[0,.25,.5,.75,.9,1]))
    print("conv6 bias",W[pre+"_conv6_b"])
    print("fc1 input column norms",np.linalg.norm(W[pre+"_fc1_w"],axis=0))
    print("fc2 column norms",np.linalg.norm(W[pre+"_fc2_w"],axis=0))
for layer in ("conv6_w","fc1_w"):
    for p,q in (("A","base"),("B","base"),("A","B")):
        d=(W[p+"_"+layer]-W[q+"_"+layer]).reshape(128,-1)
        s=np.linalg.svd(d,compute_uv=False)
        print("DELTA",p,q,layer,"singular values",s)
