# WHY: Inspect weight-only ranking boundaries to finalize a fixed-width, block-diagonal packing design.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=170)
for p in ("A","B"):
    a=np.load("/work/"+p+"_saliency.npz")
    f=np.asarray(W[p+"_fc1_w"])
    print("\n",p)
    for key in ("conv6_update","fc1_update"):
        s=a[key]; order=np.argsort(-s)
        print(key,"sorted scores",s[order])
        print("ranks 49--80: rank index score")
        print(np.c_[np.arange(49,81),order[48:80],s[order[48:80]]])
    if p=="B":
        order=np.argsort(-a["fc1_update"])
        print("B fc1 ranks 45--80: index update norm rowsum bias delta-bias outputnorm")
        j=order[44:80]
        print(np.c_[j,a["fc1_update"][j],f.sum(1)[j],W[p+"_fc1_b"][j],
                     (W[p+"_fc1_b"]-W["base_fc1_b"])[j],a["fc1_out"][j]])
