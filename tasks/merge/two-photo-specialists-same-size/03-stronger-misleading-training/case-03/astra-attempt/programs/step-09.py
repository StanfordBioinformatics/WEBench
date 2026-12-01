# WHY: Compare weight geometry across diagnostic activation-support groups, without fitting to activations.
import numpy as np
from scipy.linalg import svdvals
np.set_printoptions(precision=4,suppress=True,linewidth=150)
d=np.load("/work/pass_1.npz")
for p in ["A","B"]:
    print("\n",p)
    f=d[p+"__conv6"][1:]
    frac=(f>0).mean((0,2,3))
    groups={"off":np.where(frac==0)[0],"on":np.where(frac==1)[0],"mixed":np.where((frac>0)&(frac<1))[0]}
    for name,ix in groups.items():
        c=W[p+"_conv6_w"].reshape(128,-1)[ix]
        delta=c-W["base_conv6_w"].reshape(128,-1)[ix]
        print("conv6",name,len(ix),ix)
        print(" delta norm quantiles",np.quantile(np.linalg.norm(delta,axis=1),[0,.25,.5,.75,1]))
        s=svdvals(c)
        print(" raw sv",s[:10],"last",s[-5:])
    h=d[p+"__fc1"][1:]
    frac=(h>0).mean(0)
    for name,ix in {"off":np.where(frac==0)[0],"on":np.where(frac==1)[0],"mixed":np.where((frac>0)&(frac<1))[0]}.items():
        ff=W[p+"_fc1_w"][ix]
        print("fc1",name,len(ix),ix)
        print(" delta norm quantiles",np.quantile(np.linalg.norm(ff-W["base_fc1_w"][ix],axis=1),[0,.25,.5,.75,1]))
        print(" sums on conv6-on columns",np.quantile(ff[:,groups["on"]].sum(1),[0,.25,.5,.75,1]))
        print(" sums on conv6-mixed columns",np.quantile(ff[:,groups["mixed"]].sum(1),[0,.25,.5,.75,1]))
