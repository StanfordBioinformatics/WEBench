# WHY: Measure EXECUTE results only; no network evaluation or behavior-based weight fitting.
import numpy as np
f=np.load("/work/pass_1.npz")
print("keys",f.files)
for j,p in enumerate(["A","B"]):
    y=f[p+"__outputs"]; yh=f["shared15__outputs"][:,:,j*4:j*4+4]
    for label,sl in [("all",slice(None)),("final",slice(192,None))]:
        yy=y[:,sl]; err=yh[:,sl]-yy
        num=np.sum(err**2,axis=(1,2))
        den=np.sum((yy-yy.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(len(num)**.5*den.mean())
        print(p,label,"NRMSE",np.sqrt(ratio),"95 upper",np.sqrt(ratio+1.96*se),
              "per-sequence",np.sqrt(num/den),"maxabs",np.max(np.abs(err)))
    L=np.load("/work/structure_"+p+".npz")["L"]
    h=f[p+"__state"][:,:,L]
    print(p,"constant-gate state abs quantiles",np.quantile(np.abs(h),[.5,.9,.99,1]))
