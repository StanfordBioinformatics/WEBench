# WHY: Summarize EXECUTE measurements without fitting, and inspect weight-only row changes.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
p=np.load("/work/pass_1.npz")
print("keys",p.files)
for s in ("base","A","B"):
    print("\n",s)
    for k in ("conv5","conv6","pooled","fc1"):
        a=p[s+"__"+k]
        print(k,"min/max/mean",a.min(),a.max(),a.mean(),"nonzero",np.mean(a>0))
        if k in ("pooled","fc1"):
            print("active counts",np.sum(a>0,axis=1))
            print("mean by channel",a.mean(axis=0))
    print("logits",p[s+"__outputs"])
for s in ("A","B"):
    d=W[s+"_conv6_w"]-W["base_conv6_w"]
    d=d.reshape(128,-1)
    u,v,t=np.linalg.svd(d,full_matrices=False)
    print(s,"delta singulars",v[:15])
    print(s,"delta top-left vector",u[:,0])
    print(s,"fc1 delta row norms",np.linalg.norm(W[s+"_fc1_w"]-W["base_fc1_w"],axis=1))
