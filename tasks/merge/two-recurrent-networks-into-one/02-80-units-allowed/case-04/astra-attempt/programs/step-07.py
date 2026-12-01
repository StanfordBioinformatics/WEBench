# WHY: Evaluate the fixed candidate using EXECUTE outputs and the specified per-sequence delta-method confidence rule.
import numpy as np
R=np.load("/work/pass_1.npz")
print("keys",R.files)
for j,p in enumerate(("A","B")):
    y=R[p+"__outputs"]; yh=R["cubic49__outputs"][:,:,4*j:4*j+4]
    for name,sl in (("E",slice(None)),("F",slice(192,None))):
        yy=y[:,sl]; hh=yh[:,sl]
        mu=yy.mean(axis=(0,1))
        num=np.sum((hh-yy)**2,axis=(1,2))
        den=np.sum((yy-mu)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        print(name+"_"+p,"estimate",np.sqrt(ratio),"95% upper",upper,"per-sequence RMS",np.sqrt(num/den))
    pt=np.load("/work/parts_"+p+".npz"); h=R[p+"__state"][:,:,pt["lin"]]
    print(p,"constant-gate state abs quantiles",np.quantile(np.abs(h),[.5,.9,.99,1]))
print("candidate finite",np.all(np.isfinite(R["cubic49__outputs"])))
