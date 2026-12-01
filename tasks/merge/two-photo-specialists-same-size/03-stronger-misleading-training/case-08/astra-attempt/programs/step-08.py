# WHY: Analyze EXECUTE results for inactive units; this code performs no network evaluation or fitting.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
passes=[np.load(f"/work/pass_{i}.npz") for i in [1,2,3]]
print("keys",passes[0].files)
for p in ["A","B"]:
    print("\nNETWORK",p)
    for layer in ["conv6","pooled","fc1"]:
        a=np.concatenate([r[p+"__"+layer] for r in passes],axis=0)
        axes=(0,2,3) if a.ndim==4 else (0,)
        mx=a.max(axis=axes)
        mean=a.mean(axis=axes)
        freq=(a>0).mean(axis=axes)
        print(layer, "max",mx)
        print("means",mean)
        print("positive frequency",freq)
        print("zero units", np.flatnonzero(mx==0), "count",np.sum(mx==0))
        print("max quantiles",np.quantile(mx,[0,.1,.25,.5,.75,.9,1]))
        if layer=="fc1":
            d=np.linalg.norm(W[p+"_fc1_w"]-W["base_fc1_w"],axis=1)
            print("delta norms zero/nonzero",d[mx==0],d[mx>0])
