# WHY: Inspect sign structure and dominant update directions for potentially inactive units, without evaluating any inputs.
import numpy as np
Z=np.load("/work/source_weights.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=200)
for layer,n in [("conv5",128),("conv6",128),("fc1",128)]:
    print("\n",layer)
    for p in (["base"] if layer=="conv5" else ["base","A","B"]):
        w=Z[p+"_"+layer+"_w"].reshape(n,-1); b=Z[p+"_"+layer+"_b"]
        pos=(w>0).mean(axis=1); sums=w.sum(axis=1)
        print(p,"positive fraction",np.quantile(pos,[0,.1,.25,.5,.75,.9,1]),
              "row sums",np.quantile(sums,[0,.1,.25,.5,.75,.9,1]),
              "bias",np.quantile(b,[0,.25,.5,.75,1]))
        if layer!="conv5" and p!="base":
            d=w-Z["base_"+layer+"_w"].reshape(n,-1)
            u,s,v=np.linalg.svd(d,full_matrices=False)
            print("top right sing direction, positive fraction",np.mean(v[0]>0),
                  "cos to ones",v[0].sum()/np.sqrt(v.shape[1]),
                  "left direction",np.quantile(u[:,0],[0,.1,.25,.5,.75,.9,1]))
            print("sorted row sums",np.round(np.sort(sums),2))
            print("top 10 positive-fraction-smallest units",np.argsort(pos)[:10])
    if layer in ["conv6","fc1"]:
        a=Z["A_"+layer+"_w"].reshape(n,-1); b=Z["B_"+layer+"_w"].reshape(n,-1)
        print("A/B row sums correlation",np.corrcoef(a.sum(1),b.sum(1))[0,1])
