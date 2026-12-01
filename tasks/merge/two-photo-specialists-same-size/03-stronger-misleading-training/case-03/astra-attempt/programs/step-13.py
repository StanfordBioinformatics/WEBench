# WHY: Analyze EXECUTE measurements and weight connectivity; no fitting or new forward computation.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=150)
d=np.load("/work/pass_2.npz")
cl=np.load("/work/weight_clusters.npz")
for p in ["A","B"]:
    print("\n",p)
    f=d[p+"__conv6"]; h=d[p+"__fc1"]
    frac=(f>0).mean((0,2,3))
    print("conv6 zero",np.where(frac==0)[0])
    print("conv6 always-on",np.where(frac==1)[0])
    print("conv6 mixed [idx, frac, mean, max]")
    ix=np.where((frac>0)&(frac<1))[0]
    print(np.c_[ix,frac[ix],f.mean((0,2,3))[ix],f.max((0,2,3))[ix]])
    hf=(h>0).mean(0)
    print("fc1 zero",np.where(hf==0)[0])
    print("fc1 always-on",np.where(hf==1)[0])
    print("fc1 mixed",np.c_[np.where((hf>0)&(hf<1))[0], hf[(hf>0)&(hf<1)]])
    labs=cl[p+"_conv6_k3"]
    print("fc1 weight sums per conv6 cluster, by fc1 unit")
    sums=np.array([W[p+"_fc1_w"][:,labs==j].sum(1) for j in range(3)]).T
    print(np.c_[np.arange(128),sums,hf].round(3))
