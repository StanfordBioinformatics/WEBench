# WHY: Aggregate held-out EXECUTE measurements and audit the unchanged submission; no fitting is performed.
import numpy as np
ys={s:[] for s in ["A","B"]}
pred=[]
for i in range(1,6):
    p=np.load(f"/work/pass_{i}.npz")
    for s in ys:
        ys[s].append(p[s+"__outputs"])
    pred.append(p[("shared_linear" if i==1 else "answer")+"__outputs"])
pred=np.concatenate(pred)
report={}
for si,s in enumerate(["A","B"]):
    y=np.concatenate(ys[s])
    yh=pred[:,:,4*si:4*si+4]
    for label,start in [("E",0),("F",192)]:
        a,b=y[:,start:],yh[:,start:]
        num=np.sum((a-b)**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        report[s+"_"+label]=[float(np.sqrt(ratio)),float(upper)]
        print(s,label,"RMS ratio",np.sqrt(ratio),"95% upper",upper)
    print(s,"maximum absolute output error",np.max(np.abs(y-yh)))
print("All measured outputs finite:",np.all(np.isfinite(pred)))
a=np.load("/work/answer.npz")
for k in a.files:
    print(k,a[k].shape,a[k].dtype,"finite",np.all(np.isfinite(a[k])),
          "max magnitude",np.max(np.abs(a[k])))
import json
with open("/work/validation_summary.json","w") as f:
    json.dump({"sequences":25,"passes":[1,2,3,4,5],"errors":report},f,indent=2)
