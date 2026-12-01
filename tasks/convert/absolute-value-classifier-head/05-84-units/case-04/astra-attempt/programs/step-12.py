# WHY: Analyze saved EXECUTE measurements and compare already-built candidates.
import numpy as np
N=2.777888055906951
p1=np.load("/work/pass_1.npz")
print("pass1 keys",p1.files)
Y=p1["source__outputs"]; H=p1["source__hidden"]
for passid in (2,3,4):
    p=np.load(f"/work/pass_{passid}.npz")
    key=[k for k in p.files if k.endswith("__outputs")][0]
    y=p[key]; err=np.sqrt(np.mean((y-Y)**2,axis=1))
    bound=np.sqrt(np.mean(err**2)+1.96*np.std(err**2,ddof=1)/np.sqrt(len(err)))/N
    print(key,"RMS/N",np.sqrt(np.mean(err**2))/N,"small-sample upper",bound,
          "max/N",max(err)/N,"class matches",np.sum(y.argmax(1)==Y.argmax(1)))
    print("per-vector relative errors",np.round(err/N,5))
P=np.load("/work/partition.npz")
for tag,ids in [("positive-summary",P["active"]),("negative-summary",P["inactive"])]:
    print(tag)
    for i in ids:
        print(int(i),"observed min/max",H[:,i].min(),H[:,i].max(),
              "positive count",np.count_nonzero(H[:,i]>0))
