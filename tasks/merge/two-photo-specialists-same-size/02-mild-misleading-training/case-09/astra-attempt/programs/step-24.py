# WHY: Diagnose the recorded source activations using pre-existing weight-derived groups.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
r=np.load("/work/pass_2.npz")
groups=np.load("/work/fc1_groups.npz")
cl=np.load("/work/class_diagnostics.npz")
for p in ["A","B"]:
    print("\n",p)
    for label,ix in [("weak fc1",groups[p+"_fc1_low"]),("specialized fc1",groups[p+"_fc1_high"])]:
        a=r[p+"__fc1"][:,ix]
        print(label,"mean per image",a.mean(1),"zero fractions",(a==0).mean(1),
              "max",a.max())
        print("channel means quantiles",np.quantile(a.mean(0),[0,.1,.25,.5,.75,.9,1]))
    print("fc1 selected weak-unit values",r[p+"__fc1"][:,[0,4,16,24,25,59,64,75,79,92,99,125]].T)
    g=r[p+"__pooled"]
    print("conv6 means",g.mean(0))
    print("conv6 positive spatial fraction",(r[p+"__conv6"]>0).mean(axis=(0,2,3)))
    print("conv6 selected channel pooled values",g[:,([12,21,40,81,84,87,95,106,124,126] if p=="A" else [9,17,25,30,31,38,58,94,100,104])].T)
