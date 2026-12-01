# WHY: Evaluate the already-built candidate using EXECUTE outputs, and summarize measured source activations without fitting.
import numpy as np
D=np.load("/work/pass_1.npz")
P=np.load("/work/linear_parts.npz")
print("Keys",list(D.keys()))
for p,sl in (("A",slice(0,4)),("B",slice(4,8))):
    y=D[p+"__outputs"]; yh=D["linear_merge__outputs"][:,:,sl]
    for label,steps in (("E",slice(None)),("F",slice(192,256))):
        a=y[:,steps]; d=yh[:,steps]-a
        num=np.sum(d*d,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        influence=(num-ratio*den)/den.mean()
        se=np.std(influence,ddof=1)/np.sqrt(len(num))
        print(p,label,"NRMSE",np.sqrt(ratio),"95% upper",np.sqrt(max(0,ratio+1.96*se)),
              "max abs error",abs(d).max(),"output rms variation",np.sqrt(den.sum()/a.size))
    for act in ("state","new_gate"):
        a=D[p+"__"+act][:,:,P[p+"_l"]]
        print(p,act,"constant-gate block: absmax",abs(a).max(),"RMS",np.sqrt(np.mean(a*a)),
              "abs quantiles",np.quantile(abs(a),[.5,.9,.99,.999]))
