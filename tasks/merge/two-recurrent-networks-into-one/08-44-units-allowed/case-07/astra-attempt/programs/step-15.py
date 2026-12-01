# WHY: Summarize validation outputs from EXECUTE with the specified sequence-level delta-method intervals.
import numpy as np
first=np.load("/work/pass_1.npz")
ys={p:[first[p+"__outputs"]] for p in ["A","B"]}
pred=[first["colored__outputs"]]
for j in range(2,8):
    d=np.load(f"/work/pass_{j}.npz")
    for p in ys:
        ys[p].append(d[p+"__outputs"])
    pred.append(d["answer__outputs"])
pred=np.concatenate(pred)
assert np.isfinite(pred).all()
report={}
for p,sl in [("A",slice(0,4)),("B",slice(4,8))]:
    yall=np.concatenate(ys[p])
    for label,ts in [("E",slice(None)),("F",slice(192,None))]:
        y=yall[:,ts]; yh=pred[:,ts,sl]
        mean=y.mean(axis=(0,1))
        num=np.sum((yh-y)**2,axis=(1,2))
        den=np.sum((y-mean)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        point=float(np.sqrt(ratio)); upper=float(np.sqrt(max(0,ratio+1.96*se)))
        report[label+"_"+p]=(point,upper)
        print(label+"_"+p,"estimate",point,"95% upper",upper)
print("sequences",len(pred),"all outputs finite",np.isfinite(pred).all())
a=np.load("/work/answer.npz"); b=np.load("/work/colored.npz")
print("unchanged since construction",all(np.array_equal(a[k],b[k]) for k in a.files))
with open("/work/validation_report.txt","w") as f:
    f.write("32 sequences, EXECUTE passes 1-7\n"+repr(report)+"\n")
