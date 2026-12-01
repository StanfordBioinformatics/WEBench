# WHY: Summarize EXECUTE pass 1 without running any network or fitting weights.
import numpy as np
D=np.load("/work/pass_1.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print(D.files)
for p in ["base","A","B"]:
    print("\n",p)
    for l in ["conv5","conv6","fc1"]:
        x=D[p+"__"+l]
        if x.ndim==4:
            mean=x.mean((0,2,3)); rate=(x>0).mean((0,2,3))
        else:
            mean=x.mean(0); rate=(x>0).mean(0)
        print(l,"per sample nonzero",[(xx>0).mean() for xx in x])
        print(l,"mean per channel",mean)
        print(l,"active rate",rate)
        print(l,"counts: never, intermittent, always",((rate==0).sum(),((rate>0)&(rate<1)).sum(),(rate==1).sum()))
    print("outputs",D[p+"__outputs"])
