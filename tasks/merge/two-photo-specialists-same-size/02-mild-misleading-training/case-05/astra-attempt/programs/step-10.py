# WHY: Detect contraction versus feature learning using weight norms, update signs, and bias changes.
import numpy as np
w=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for s in ["A","B"]:
    for layer in ["conv6","fc1"]:
        v=w["base_"+layer+"_w"].reshape(128,-1)
        a=w[s+"_"+layer+"_w"].reshape(128,-1); d=a-v
        e=(a*a).sum(1)-(v*v).sum(1)
        shrink=-(d*v).sum(1)/np.maximum((d*d).sum(1),1e-20)
        ratio=np.linalg.norm(a,axis=1)/np.linalg.norm(v,axis=1)
        frac=(d>0).mean(1); db=w[s+"_"+layer+"_b"]-w["base_"+layer+"_b"]
        print("\n",s,layer,"ratio sorted",np.sort(ratio))
        print("counts ratio>t",[(t,int((ratio>t).sum())) for t in [.95,1,1.025,1.05,1.1,1.15,1.2]])
        print("positive update fraction quantiles",np.quantile(frac,[0,.1,.25,.5,.75,.9,1]))
        print("index, norm ratio, contraction ratio, positive update fraction, bias change")
        for i in range(128):
            print(i,round(ratio[i],3),round(shrink[i],2),round(frac[i],2),round(db[i],4),end="; ")
        print()
