# WHY: Analyze saved EXECUTE outputs and states for the already-built candidate; no network is run and no weights are fitted.
import numpy as np
d=np.load("/work/pass_1.npz")
U=np.load("/work/reduction16.npz")["U"]
linear=[]
for p,off in (("A",0),("B",4)):
    y=d[p+"__outputs"]
    yh=d["linear16__outputs"][:,:,off:off+4]
    print("\n",p)
    for label,sl in (("E",slice(None)),("F",slice(192,None))):
        a=y[:,sl]; e=yh[:,sl]-a
        ns=np.sum(e*e,axis=(1,2))
        ds=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=ns.mean()/ds.mean()
        se=np.std(ns-ratio*ds,ddof=1)/np.sqrt(len(ns))/ds.mean()
        print(label,"NRMSE",np.sqrt(ratio),"95% upper",np.sqrt(max(ratio+1.96*se,0)),
              "max abs error",np.max(np.abs(e)),"output std",a.std(axis=(0,1)))
    s=np.load("/work/structure_"+p+".npz")
    h=d[p+"__state"][:,:,s["const"]]
    linear.append(h)
    print("filter state abs quantiles",np.quantile(np.abs(h),[.5,.9,.99,1]))
    print("core state max",np.max(np.abs(d[p+"__state"][:,:,s["core"]])))
L=np.concatenate(linear,axis=-1)
res=L-(L@U)@U.T
print("filter off-subspace RMS",np.sqrt(np.mean(res**2)),"max",np.max(np.abs(res)))
print("total filter RMS",np.sqrt(np.mean(L**2)))
