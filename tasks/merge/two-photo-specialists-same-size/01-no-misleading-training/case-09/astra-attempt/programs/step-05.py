# WHY: Summarize EXECUTE results; no network computations or fitting.
import numpy as np
d=np.load("/work/pass_1.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print(d.files)
for p in ("base","A","B"):
    print("\n",p)
    for l in ("conv5","conv6","pooled","fc1"):
        a=d[p+"__"+l]
        axes=(0,2,3) if a.ndim==4 else (0,)
        means=a.mean(axis=axes); maxima=a.max(axis=axes)
        print(l,"sample means",a.reshape(4,-1).mean(axis=1),
              "sample zero fractions",(a.reshape(4,-1)==0).mean(axis=1),
              "always-zero channel count",np.sum(maxima==0))
        if l in ("conv6","fc1"):
            print("channel means",means)
            print("channel maxima",maxima)
    print("outputs",d[p+"__outputs"])
