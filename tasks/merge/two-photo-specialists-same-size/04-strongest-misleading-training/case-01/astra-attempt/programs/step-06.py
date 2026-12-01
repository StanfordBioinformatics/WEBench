# WHY: Analyze saved EXECUTE measurements only; no forward computation or fitting.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
r=np.load("/work/pass_1.npz")
for p in ["A","B"]:
    print("\nNETWORK",p)
    for layer in ["conv6","fc1"]:
        x=r[p+"__"+layer]
        y=x.transpose(1,0,*range(2,x.ndim)).reshape(128,-1)
        frac=(y>0).mean(1)
        print(layer,"positive fraction quantiles",np.percentile(frac,[0,10,25,50,75,90,100]))
        print("all zero",np.where(frac==0)[0],"count",sum(frac==0))
        print("all positive",np.where(frac==1)[0],"count",sum(frac==1))
        print("mean",y.mean(1))
        print("fraction positive",frac)
        print("max per sample",x.reshape(8,-1).max(1))
    print("logits",r[p+"__outputs"])
