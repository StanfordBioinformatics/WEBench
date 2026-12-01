# WHY: Measure errors from EXECUTE Passes 1 and 2 without changing the candidate.
import numpy as np
S=np.load("/work/pass_1.npz"); P=np.load("/work/pass_2.npz")
for j,p in enumerate(("A","B")):
    y=S[p+"__outputs"]; yh=P["answer__outputs"][:,:,4*j:4*j+4]
    for name,sl in (("E",slice(None)),("F",slice(192,None))):
        a=y[:,sl]; e=yh[:,sl]-a
        num=np.sum(e*e,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(p,name,"point",np.sqrt(ratio),"95% upper",np.sqrt(max(0,ratio+1.96*se)),
              "per-output RMSE",np.sqrt(np.mean(e*e,axis=(0,1))),
              "mean error",e.mean(axis=(0,1)))
