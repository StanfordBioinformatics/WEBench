# WHY: Compare weight-derived saliency measures with saved diagnostic activity, without fitting weights to it.
import numpy as np
p=np.load("/work/pass_3.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for pre in ["A","B"]:
    print("\n",pre)
    for layer,act in [("conv6_w","pooled"),("fc1_w","fc1")]:
        z=W[pre+"_"+layer].reshape(128,-1)
        d=z-W["base_"+layer].reshape(128,-1)
        a=p[pre+"__"+act]
        mean=a.mean(0); mx=a.max(0)
        dn=np.linalg.norm(d,axis=1)
        out=(W[pre+"_fc1_w"] if layer=="conv6_w" else W[pre+"_fc2_w"])
        out=out-out.mean(0,keepdims=True) if layer=="fc1_w" else out
        on=np.linalg.norm(out,axis=0)
        print(layer,"mean activity quantiles",np.quantile(mean,[0,.1,.25,.5,.75,.9,1]))
        print("counts",[(t,int(sum(mean>t))) for t in [0,.001,.01,.05,.1,.2]])
        print("idx, activity-mean, activity-max, incoming-delta-norm, outgoing-norm")
        for i in np.argsort(mean)[::-1]:
            print(i,*np.round([mean[i],mx[i],dn[i],on[i]],3))
