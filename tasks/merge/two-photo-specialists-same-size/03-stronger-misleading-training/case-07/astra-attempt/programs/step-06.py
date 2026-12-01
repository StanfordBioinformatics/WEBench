# WHY: Summarize EXECUTE results without fitting; relate channel activity to weight-only signs and magnitudes.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
D=np.load("/work/pass_1.npz")
print("keys",D.files)
for p in ["base","A","B"]:
    print("\n",p)
    for k in ["conv5","conv6","pooled","fc1"]:
        a=D[p+"__"+k]
        print(k,"positive fraction",np.mean(a>0),"mean/max",a.mean(),a.max())
        if k in ["conv6","fc1"]:
            axes=(0,2,3) if a.ndim==4 else (0,)
            active=(a>0).mean(axis=axes)
            print("activity by channel:",active)
            print("all-zero units",np.flatnonzero(active==0))
    print("outputs",D[p+"__outputs"])
for p in ["A","B"]:
    a=W[p+"_conv6_w"].reshape(128,-1)
    print(p,"conv6 sums",a.sum(1))
    print(p,"conv6 positive fraction by row",np.mean(a>0,axis=1))
    print(p,"fc1 row sums",W[p+"_fc1_w"].sum(1))
