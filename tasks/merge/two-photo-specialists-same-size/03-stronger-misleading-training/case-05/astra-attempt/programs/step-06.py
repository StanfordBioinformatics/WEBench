# WHY: Compare weight-derived change directions with diagnostic summaries; no behavioral fitting or weight changes.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
r=np.load("/work/pass_1.npz")
for s in ["base","A","B"]:
    print("\nPER-PROBE",s)
    for i in range(4):
        f=r[s+"__conv6"][i]; h=r[s+"__fc1"][i]
        print(i,"conv5 mean",r[s+"__conv5"][i].mean(),
              "conv6 mean",f.mean(),"on/off/mixed",
              (np.all(f>0,axis=(1,2)).sum(),np.all(f==0,axis=(1,2)).sum(),np.any(f>0,axis=(1,2)).sum()),
              "fc1 mean/on",h.mean(),np.sum(h>0))
for name in ["conv6_w","fc1_w"]:
    d=np.concatenate([(W[s+"_"+name]-W["base_"+name]).reshape(128,-1) for s in ["A","B"]])
    u,sv,vt=np.linalg.svd(d,full_matrices=False)
    print("\nSTACKED DELTA",name,"top singulars",sv[:12])
    coord=d@vt[:4].T
    for n,s in enumerate(["A","B"]):
        a=coord[n*128:(n+1)*128]
        if name=="conv6_w":
            z=r[s+"__conv6"]
            mu=z.mean(axis=(0,2,3)); nz=(z>0).mean(axis=(0,2,3))
        else:
            z=r[s+"__fc1"]
            mu=z.mean(axis=0); nz=(z>0).mean(axis=0)
        print(s, "index, delta principal coordinates, diagnostic mean, positive fraction")
        print(np.column_stack([np.arange(128),a,mu,nz]))
