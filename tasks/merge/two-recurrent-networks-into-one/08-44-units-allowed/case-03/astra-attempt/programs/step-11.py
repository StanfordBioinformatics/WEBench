# WHY: Measure fixed-candidate errors and delta-method confidence bounds from EXECUTE outputs, without changing weights.
import numpy as np, json
p1=np.load("/work/pass_1.npz")
p2=np.load("/work/pass_2.npz")
p3=np.load("/work/pass_3.npz")
p4=np.load("/work/pass_4.npz")
yh=np.concatenate([p1["linear_shared__outputs"],p4["answer__outputs"]])
results={}
for j,(name,pnew) in enumerate([("A",p2),("B",p3)]):
    y=np.concatenate([p1[name+"__outputs"],pnew[name+"__outputs"]])
    for gate,sl in [("E",slice(None)),("F",slice(192,None))]:
        a=y[:,sl]; b=yh[:,sl,4*j:4*j+4]
        num=np.sum((a-b)**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(a))/den.mean()
        result=dict(error=float(np.sqrt(ratio)),upper95=float(np.sqrt(ratio+1.96*se)),
                    max_absolute_error=float(np.max(np.abs(a-b))),sequences=len(a))
        results[gate+"_"+name]=result
        print(gate+"_"+name,result)
print("All outputs finite:",bool(np.all(np.isfinite(yh))))
with open("/work/validation_summary.json","w") as f:
    json.dump(results,f,indent=2)
