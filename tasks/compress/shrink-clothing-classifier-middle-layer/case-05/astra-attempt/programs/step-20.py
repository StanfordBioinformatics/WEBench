# WHY: Compare already-built candidates using saved EXECUTE logits; do not fit or modify weights.
import numpy as np, json
from scipy.special import logsumexp, softmax
manifest=json.load(open("/work/candidates.json"))
def load(p):
    z=np.load("/work/pass_%d.npz"%p)
    return np.asarray(z[z.files[0]],dtype=np.float64)
t=load(1)
print("source keys",np.load("/work/pass_1.npz").files)
print("source shape",t.shape)
tc=t-t.mean(axis=1,keepdims=True)
tp=t.argmax(axis=1)
prob=softmax(t,axis=1)
results=[]
for i,entry in enumerate(manifest):
    y=load(i+2)
    yc=y-y.mean(axis=1,keepdims=True)
    agreement=np.mean(tp==y.argmax(axis=1))
    kl=np.mean(np.sum(prob*(t-logsumexp(t,axis=1,keepdims=True)
                           -y+logsumexp(y,axis=1,keepdims=True)),axis=1))
    ce=np.mean(logsumexp(y,axis=1)-y[np.arange(len(y)),tp])
    err=np.sqrt(np.mean((yc-tc)**2))
    pairmargin=[]
    for j in range(len(t)):
        top=np.argsort(t[j])[-2:]
        pairmargin.append((y[j,top[1]]-y[j,top[0]])-(t[j,top[1]]-t[j,top[0]]))
    entry2=dict(name=entry["name"],agreement=float(agreement),KL=float(kl),
                source_class_NLL=float(ce),centered_RMSE=float(err),
                top_two_margin_RMSE=float(np.sqrt(np.mean(np.array(pairmargin)**2))))
    results.append(entry2)
    print(entry["name"],"matches",int(agreement*len(t)),"/16",
          "KL",round(kl,4),"NLL",round(ce,4),"RMSE",round(err,3),
          "top2 RMSE",round(entry2["top_two_margin_RMSE"],3),
          "disagree",np.flatnonzero(tp!=y.argmax(axis=1)).tolist())
with open("/work/comparison_initial.json","w") as f: json.dump(results,f,indent=2)
