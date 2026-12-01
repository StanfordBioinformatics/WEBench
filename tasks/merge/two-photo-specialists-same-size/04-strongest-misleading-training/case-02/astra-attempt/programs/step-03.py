# WHY: Analyze signs and dominant weight directions to investigate possible affine/dead-channel structure.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for s in ["base","A","B"]:
    print("\nSOURCE",s)
    for layer in ["conv6_w","fc1_w"]:
        m=W[s+"_"+layer].reshape(128,-1)
        u,sv,vt=np.linalg.svd(m,full_matrices=False)
        print(layer,"row sums quantiles",np.quantile(m.sum(1),[0,.1,.25,.5,.75,.9,1]))
        print(layer,"positive fractions quantiles",np.quantile((m>0).mean(1),[0,.1,.25,.5,.75,.9,1]))
        print(layer,"dominant right vector quantiles",np.quantile(vt[0],[0,.1,.25,.5,.75,.9,1]))
        print(layer,"row sums",m.sum(1))
    m=W[s+"_conv6_w"].reshape(128,-1)
    print("conv6 bias",W[s+"_conv6_b"])
    if s!="base":
        delta=m-W["base_conv6_w"].reshape(128,-1)
        u,sv,vt=np.linalg.svd(delta,full_matrices=False)
        print("delta first right positive fraction",np.mean(vt[0]>0),
              "quantiles",np.quantile(vt[0],[0,.1,.5,.9,1]))
        print("delta first left",u[:,0]*sv[0])
        print("fc1 input column sum",W[s+"_fc1_w"].sum(0))
