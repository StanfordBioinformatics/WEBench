# WHY: Evaluate the fixed candidate using EXECUTE outputs only; no weights are changed.
import numpy as np
S=np.load("/work/pass_1.npz"); Q=np.load("/work/pass_2.npz")
yh=Q["answer__outputs"]
for p,off in [("A",0),("B",4)]:
    y=S[p+"__outputs"]
    for label,start in [("E",0),("F",192)]:
        a=y[:,start:]; b=yh[:,start:,off:off+4]
        mean=a.mean(axis=(0,1),keepdims=True)
        num=np.sum((a-b)**2,axis=(1,2)); den=np.sum((a-mean)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        influence=(num-ratio*den)/den.mean()
        se=np.std(influence,ddof=1)/np.sqrt(len(num))
        upper=np.sqrt(max(0,ratio+1.96*se))
        print(label+"_"+p,"error",np.sqrt(ratio),"95% upper",upper,
              "per-sequence errors",np.sqrt(num/den))
print("shared block state maximum",np.max(np.abs(Q["answer__state"][:,:,:12])))
