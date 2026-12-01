# WHY: Analyze EXECUTE Pass 1 outputs and states for validation and approximation diagnostics; do not modify or fit weights.
import numpy as np
P=np.load("/work/pass_1.npz")
print("keys",P.files)
L=np.load("/work/linear_analysis.npz")
R=np.load("/work/reduction.npz")
pred=P["answer__outputs"]
for j,p in enumerate(("A","B")):
    y=P[p+"__outputs"]; yh=pred[:,:,4*j:4*j+4]
    print("\n",p)
    for name,sl in (("E",slice(None)),("F",slice(192,None))):
        a=y[:,sl]; e=yh[:,sl]-a
        num=np.sum(e*e,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(name,"point",np.sqrt(ratio),"95% upper",np.sqrt(max(0,ratio+1.96*se)),
              "per-output RMSE",np.sqrt(np.mean(e*e,axis=(0,1))),
              "source std",np.std(a,axis=(0,1)))
    h=P[p+"__state"][:,:,L[p+"_L"]]
    print("linear-block state abs quantiles",np.quantile(np.abs(h),[.5,.9,.99,1]))
both=np.concatenate([P[p+"__state"][:,:,L[p+"_L"]] for p in ("A","B")],axis=2)
U=R["U"]
res=both-(both@U)@U.T
print("source state off shared linear subspace RMS/max",
      np.sqrt(np.mean(res**2)),np.max(np.abs(res)))
lift=R["lift"]
err=both-P["answer__state"][:,:,:13]@lift.T/1e-4
for p,sl in (("A",slice(0,49)),("B",slice(49,None))):
    d=L[p+"_D"]
    v=err[:,:,sl]@d.T
    print(p,"linear coupling mismatch RMS per row",np.round(np.sqrt(np.mean(v*v,axis=(0,1))),5))
