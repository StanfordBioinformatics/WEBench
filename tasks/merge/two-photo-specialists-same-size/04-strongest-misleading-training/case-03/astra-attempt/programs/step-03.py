# WHY: Diagnose possible suppressed channels and hidden units from weight signs and changes alone.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for pre in ("base","A","B"):
    print("\n",pre)
    c=W[pre+"_conv6_w"].reshape(128,-1)
    d=c-W["base_conv6_w"].reshape(128,-1)
    f=W[pre+"_fc1_w"]
    print("conv6 weight sums",c.sum(1))
    print("conv6 positive fractions",np.mean(c>0,axis=1))
    print("conv6 delta row norms",np.linalg.norm(d,axis=1))
    print("conv6 delta row means",d.mean(1))
    print("fc1 weight sums",f.sum(1))
    print("fc1 positive fractions",np.mean(f>0,axis=1))
    print("fc1 delta row norms",np.linalg.norm(f-W["base_fc1_w"],axis=1))
    print("fc1 biases",W[pre+"_fc1_b"])
for layer in ("conv6_w","fc1_w"):
    for pre in ("A","B"):
        d=(W[pre+"_"+layer]-W["base_"+layer]).reshape(128,-1)
        u,s,v=np.linalg.svd(d,full_matrices=False)
        print("leading delta",pre,layer,"u",u[:,0],"v quantiles",np.quantile(v[0],[0,.1,.5,.9,1]))
