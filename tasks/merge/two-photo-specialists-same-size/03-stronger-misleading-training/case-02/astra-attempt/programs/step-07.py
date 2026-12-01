# WHY: Analyze already-recorded activation signs and weight changes to distinguish suppression from an approximately linear subnetwork.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
p=np.load("/work/pass_1.npz")
for s in ["A","B"]:
    print("\n",s)
    d=(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    u,sv,v=np.linalg.svd(d,full_matrices=False)
    z=u[:,0]*sv[0]
    if z.sum()<0: z=-z
    f=p[s+"__conv6"]
    frac=(f>0).mean(axis=(0,2,3))
    print("c6 positive spatial fraction",frac)
    print("c6 fraction per image, quantiles",
          np.quantile((f>0).mean(axis=(2,3)),[0,.25,.5,.75,1],axis=1))
    print("c6 all-positive across probes",np.where(frac==1)[0])
    print("c6 gray image pooled",p[s+"__pooled"][0])
    print("fc1 gray",p[s+"__fc1"][0])
    print("fc1 white noise",p[s+"__fc1"][1])
    bdelta=W[s+"_fc1_b"]-W["base_fc1_b"]
    print("fc1 bias delta",bdelta)
    dn=np.linalg.norm(W[s+"_fc1_w"]-W["base_fc1_w"],axis=1)
    for m in [dn<.45,dn>=.45]:
        print("fc1 subgroup size",m.sum(),"delta bias quant",np.quantile(bdelta[m],[0,.25,.5,.75,1]),
              "output colnorm quant",np.quantile(np.linalg.norm(W[s+"_fc2_w"][:,m],axis=0),[0,.25,.5,.75,1]))
