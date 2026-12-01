# WHY: Summarize EXECUTE measurements and compare them to weight structure; no fitting or network evaluation.
import numpy as np
d=np.load("/work/pass_1.npz")
print(list(d.keys()))
for p in ["base","A","B"]:
    f=d[p+"__conv6"]; g=d[p+"__pooled"]; h=d[p+"__fc1"]
    print("\n",p)
    print("conv6 active counts per image",np.count_nonzero(g,axis=1))
    print("conv6 pooled quantiles",np.quantile(g,[0,.25,.5,.75,.9,.99,1]))
    print("conv6 channel means",np.round(g.mean(axis=0),2))
    print("conv6 positive fraction",np.round((f>0).mean(axis=(0,2,3)),2))
    print("fc1 active counts per image",np.count_nonzero(h,axis=1))
    print("fc1 means",np.round(h.mean(axis=0),2))
    print("conv6 nonzero union",np.count_nonzero(g.max(axis=0)))
    print("fc1 nonzero union",np.count_nonzero(h.max(axis=0)))
print("\nconv5 means",np.round(d["base__conv5"].mean(axis=(0,2,3)),2))
for p in ["A","B"]:
    c=W[p+"_conv6_w"].reshape(128,-1)
    s=np.argsort(c.sum(1))
    print(p,"highest conv6 row sums",[(int(i),round(c.sum(1)[i],2),round(d[p+"__pooled"].mean(0)[i],2)) for i in s[-32:]])
