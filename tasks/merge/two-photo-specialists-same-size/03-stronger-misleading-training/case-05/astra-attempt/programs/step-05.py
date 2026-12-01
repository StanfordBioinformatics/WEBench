# WHY: Summarize EXECUTE diagnostics and weight statistics; do not fit or modify weights from these results.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
r=np.load("/work/pass_1.npz")
print("saved keys",r.files)
for s in ["base","A","B"]:
    print("\n",s)
    for name in ["conv5","conv6","pooled","fc1","outputs"]:
        a=r[s+"__"+name]
        print(name,"range",a.min(),a.max(),"mean",a.mean(),"zero fraction",np.mean(a==0))
        if name in ["conv6","fc1"]:
            dims=(0,2,3) if a.ndim==4 else (0,)
            mu=a.mean(axis=dims); mx=a.max(axis=dims); nz=(a>0).mean(axis=dims)
            print("per-channel mean",mu)
            print("per-channel positive fraction",nz)
            print("zero channels",np.flatnonzero(mx==0))
    for name in ["conv6_w","fc1_w"]:
        a=np.asarray(W[s+"_"+name]).reshape(128,-1)
        print(name,"row sums",a.sum(axis=1))
