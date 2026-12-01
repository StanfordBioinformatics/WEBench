# WHY: Summarize EXECUTE outputs for the four already-built candidates; this performs no network evaluation or fitting.
import numpy as np
N=2.4444730404703066
def getout(p):
    f=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",f.files)
    return f[[k for k in f.files if k.endswith("outputs")][0]]
y=getout(1)
for rank,p in zip([9,10,11,12],[2,3,4,5]):
    yh=getout(p)
    q=np.mean((yh-y)**2,axis=1)
    rms=np.sqrt(q.mean())/N
    bound=np.sqrt(q.mean()+1.96*q.std(ddof=1)/np.sqrt(len(q)))/N
    print("rank",rank,"n",len(q),"rel_RMS",rms,"RMS_bound",bound,
          "disagreements",np.count_nonzero(y.argmax(1)!=yh.argmax(1)),
          "tail",np.count_nonzero(np.sqrt(q)/N>.1),
          "max_relative",np.sqrt(q.max())/N)
    print("relative per-vector errors",np.round(np.sqrt(q)/N,5))
