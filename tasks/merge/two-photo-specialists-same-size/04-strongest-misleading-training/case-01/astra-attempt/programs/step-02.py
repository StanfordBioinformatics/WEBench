# WHY: Find weight-space redundancy and shared structure in conv6 and fc1.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=4, suppress=True, linewidth=180)
for layer in ["conv6", "fc1"]:
    mats={}
    for p in ["base","A","B"]:
        w=W[p+"_"+layer+"_w"].reshape(128,-1)
        b=W[p+"_"+layer+"_b"][:,None]
        x=np.concatenate([w,b],axis=1)
        mats[p]=x
        n=np.linalg.norm(x,axis=1)
        c=x@x.T/(n[:,None]*n[None,:])
        np.fill_diagonal(c,-2)
        j=c.argmax(1); best=c[np.arange(128),j]
        print(p,layer,"norm percentiles",np.percentile(n,[0,10,25,50,75,90,100]))
        print("nearest cos percentiles",np.percentile(best,[0,10,25,50,75,90,100]))
        pairs=sorted([(best[i],i,int(j[i])) for i in range(128)],reverse=True)
        print("top pairs",pairs[:20])
        if p!="base":
            d=np.linalg.norm(x-mats["base"],axis=1)
            print("delta per row percentiles",np.percentile(d,[0,10,25,50,75,90,100]))
        s=np.linalg.svd(x,compute_uv=False)
        print("singulars",s[:20],"tail",s[-10:])
    a,b=mats["A"],mats["B"]
    c=a@b.T/(np.linalg.norm(a,axis=1)[:,None]*np.linalg.norm(b,axis=1)[None,:])
    ri,ci=linear_sum_assignment(-c)
    print("A-B",layer,"diagonal cos",np.percentile(c.diagonal(),[0,10,25,50,75,90,100]))
    print("A-B matched cos",np.percentile(c[ri,ci],[0,10,25,50,75,90,100]),"reassigned",np.sum(ri!=ci))
for p in ["base","A","B"]:
    f=W[p+"_fc2_w"]
    fc=f-f.mean(axis=0,keepdims=True)
    print(p,"centered fc2 col norms",np.round(np.linalg.norm(fc,axis=0),4))
    print(p,"fc1 column norms",np.round(np.linalg.norm(W[p+"_fc1_w"],axis=0),4))
