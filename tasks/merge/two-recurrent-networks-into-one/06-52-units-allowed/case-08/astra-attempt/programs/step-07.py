# WHY: Analyze EXECUTE-returned outputs and states; this performs no network execution or weight fitting.
import numpy as np
d=np.load("/work/pass_1.npz"); lp=np.load("/work/linear_parts.npz")
print("Result keys:",d.files)
for p,sl in (("A",slice(0,4)),("B",slice(4,8))):
    for name,ts in (("E",slice(None)),("F",slice(192,None))):
        y=d[p+"__outputs"][:,ts,:]; yh=d["answer__outputs"][:,ts,sl]
        a=np.sum((y-yh)**2,axis=(1,2))
        b=np.sum((y-y.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=a.mean()/b.mean()
        se=np.std(a-ratio*b,ddof=1)/np.sqrt(len(a))/b.mean()
        print(p,name,"error",np.sqrt(ratio),"95% upper",np.sqrt(ratio+1.96*se),
              "sequence errors",np.sqrt(a/b),"source RMS variation",np.sqrt(b.mean()/y.shape[1]/4))
    h=d[p+"__state"][:,:,lp[p+"_lin"]]
    print(p,"linear-unit abs max",np.max(np.abs(h)),"RMS",np.sqrt(np.mean(h*h)),
          "abs quantiles",np.quantile(np.abs(h),[.5,.9,.99,.999]))
    print(p,"nonlinear-unit range",d[p+"__state"][:,:,lp[p+"_non"]].min(),
          d[p+"__state"][:,:,lp[p+"_non"]].max())
