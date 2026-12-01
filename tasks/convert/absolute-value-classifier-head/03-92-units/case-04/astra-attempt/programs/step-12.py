# WHY: Summarize only saved EXECUTE outputs and activations; no weights are fitted or changed.
import numpy as np, json
from pathlib import Path
N=2.777888055906951
ys=[]; yh=[]; hs=[]
for k in range(1,7):
    p=np.load(f"/work/pass_{k}.npz")
    ys.append(p["source__outputs"])
    yh.append(p["half_cancel__outputs"] if k==1 else p["answer__outputs"])
    hs.append(p["source__hidden"])
y=np.concatenate(ys); yhat=np.concatenate(yh); h=np.concatenate(hs)
err2=np.mean((yhat-y)**2,axis=1)
rel=np.sqrt(err2)/N
print("n",len(y),"relative RMS",np.sqrt(err2.mean())/N,
      "95% upper RMS",np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(len(y)))/N,
      "max relative error",rel.max())
print("class disagreements",np.sum(y.argmax(1)!=yhat.argmax(1)),
      "tail events",np.sum(rel>.1))
m=json.load(open("/work/design.json"))
print("active units: index, minimum measured preactivation, sign violations")
for i in m["active"]: print(i,float(h[:,i].min()),int(np.sum(h[:,i]<0)))
print("inactive units: index, maximum measured preactivation, sign violations")
for i in m["dead"]: print(i,float(h[:,i].max()),int(np.sum(h[:,i]>0)))
print("relative error quantiles",np.quantile(rel,[0,.5,.9,.95,1]))
