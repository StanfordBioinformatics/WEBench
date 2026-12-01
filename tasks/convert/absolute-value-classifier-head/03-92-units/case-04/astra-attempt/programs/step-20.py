# WHY: Compute validation statistics from returned outputs, not by evaluating a network.
import numpy as np, json
N=2.777888055906951
ys=[]; preds=[]; hs=[]
for k in range(1,14):
    p=np.load(f"/work/pass_{k}.npz")
    ys.append(p["source__outputs"])
    preds.append(p["half_cancel__outputs"] if k==1 else p["answer__outputs"])
    hs.append(p["source__hidden"])
y=np.concatenate(ys); pred=np.concatenate(preds); h=np.concatenate(hs)
r2=np.mean((pred-y)**2,axis=1)/N**2
n=len(r2)
def wilson(k,n):
    p=k/n; z=1.96
    center=(p+z*z/(2*n))/(1+z*z/n)
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return center-radius,center+radius
agree=int(np.sum(pred.argmax(1)==y.argmax(1)))
tail=int(np.sum(r2>.01))
print("n",n,"relative RMS",np.sqrt(r2.mean()),
      "RMS 95% upper",np.sqrt(r2.mean()+1.96*r2.std(ddof=1)/np.sqrt(n)),
      "max relative error",np.sqrt(r2.max()))
print("agreement",agree,"Wilson",wilson(agree,n))
print("tail",tail,"Wilson",wilson(tail,n))
m=json.load(open("/work/design.json"))
print("Presumed active sign violations:",[(i,int((h[:,i]<0).sum()),float(h[:,i].min())) for i in m["active"] if (h[:,i]<0).any()])
print("Presumed inactive sign violations:",[(i,int((h[:,i]>0).sum()),float(h[:,i].max())) for i in m["dead"] if (h[:,i]>0).any()])
