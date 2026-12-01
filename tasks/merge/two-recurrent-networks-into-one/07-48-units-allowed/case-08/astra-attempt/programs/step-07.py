# WHY: Evaluate the already-built candidate from EXECUTE results; no weights are changed.
import numpy as np
P=np.load("/work/pass_1.npz"); D=np.load("/work/linear_parts.npz")
print("Result keys:",P.files)
for i,p in enumerate(("A","B")):
    y=P[p+"__outputs"]; yh=P["linear15__outputs"][:,:,4*i:4*i+4]
    for name,sl in (("E",slice(None)),("F",slice(192,None))):
        a=y[:,sl]; b=yh[:,sl]
        num=np.sum((a-b)**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1),keepdims=True))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(p,name,"NRMSE",np.sqrt(ratio),"95% upper",np.sqrt(ratio+1.96*se),
              "max_abs_error",np.max(abs(a-b)))
    h=P[p+"__state"][:,:,D[p+"_a"]]
    print(p,"constant-gate |state| quantiles",np.quantile(abs(h),[.5,.9,.99,1]))
