# WHY: Analyze EXECUTE's returned diagnostics for the already-built candidate; do not compute network activations or fit weights.
import numpy as np
p=np.load("/work/pass_1.npz"); m=np.load("/work/pruning_maps.npz")
np.set_printoptions(precision=5,linewidth=160,suppress=True)
for j,tag in enumerate(["A","B"]):
    o=p[tag+"__outputs"]; c=p["weight_pruned__outputs"][:,j*8:(j+1)*8]
    dif=c-o; centered=dif-dif.mean(1,keepdims=True)
    print(tag,"source logits",o)
    print(tag,"candidate-source centered differences",centered,
          "max",np.max(np.abs(centered)),"argmax agreement",np.mean(o.argmax(1)==c.argmax(1)))
    for name in ["conv6","fc1"]:
        ids=m[tag+"_"+name]; drop=np.setdiff1d(np.arange(128),ids)
        act=p[tag+"__"+name]
        axes=(0,2,3) if name=="conv6" else (0,)
        means=act.mean(axis=axes); maxima=act.max(axis=axes)
        print(tag,name,"active channels",np.count_nonzero(maxima),"kept-active",np.count_nonzero(maxima[ids]),
              "dropped mean sum",means[drop].sum(),"all mean sum",means.sum())
        nz=drop[maxima[drop]>0]
        print("dropped active index/mean/max",np.c_[nz,means[nz],maxima[nz]])
        top=np.argsort(-means)[:20]
        print("largest means index/mean/max",np.c_[top,means[top],maxima[top]])
        cand=p["weight_pruned__"+name][:,j*64:(j+1)*64]
        print("retained activation max difference",np.max(np.abs(cand-act[:,ids])))
    print("conv5 global mean/std",p[tag+"__conv5"].mean(),p[tag+"__conv5"].std())
