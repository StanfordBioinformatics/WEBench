# WHY: Analyze EXECUTE results for the already-constructed candidate, without fitting or changing it.
import numpy as np
r=np.load("/work/pass_1.npz")
print("result keys",r.files)
for j,p in enumerate(("A","B")):
    y=r[p+"__outputs"]; yh=r["answer__outputs"][:,:,4*j:4*j+4]
    for name,sl in (("E",slice(None)),("F",slice(192,None))):
        a=y[:,sl]; ah=yh[:,sl]
        num=np.sum((a-ah)**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        print(p,name,"NRMSE",np.sqrt(ratio),"95% upper",upper,"per-sequence",np.sqrt(num/den))
    s=np.load("/work/structure_"+p+".npz")
    h=r[p+"__state"][:,:,s["lin"]]
    print(p,"linear-bank state abs quantiles",np.quantile(np.abs(h),[.5,.9,.99,1]))
    print(p,"output std",y.std(axis=(0,1)),"max abs output error",np.max(np.abs(y-yh)))
print("candidate shared state maximum",np.max(np.abs(r["answer__state"][:,:,30:46])))
