# WHY: Summarize EXECUTE-only validation with the stated confidence rule; verify unchanged weights.
import numpy as np
a=np.load("/work/answer.npz"); b=np.load("/work/linear_merge.npz")
print("Candidate unchanged:",all(np.array_equal(a[k],b[k]) for k in a.files))
ys={"A":[],"B":[]}; preds=[]
for p in range(1,7):
    d=np.load(f"/work/pass_{p}.npz")
    for src in ys:
        ys[src].append(d[src+"__outputs"])
    preds.append(d[("linear_merge" if p==1 else "answer")+"__outputs"])
pred=np.concatenate(preds)
print("Validation sequence count:",len(pred))
for j,src in enumerate(["A","B"]):
    y=np.concatenate(ys[src])
    for metric,sl in [("E",slice(None)),("F",slice(192,256))]:
        target=y[:,sl]; estimate=pred[:,sl,4*j:4*j+4]
        mean=target.mean(axis=(0,1))
        n=np.sum((estimate-target)**2,axis=(1,2))
        den=np.sum((target-mean)**2,axis=(1,2))
        ratio=n.mean()/den.mean()
        se=np.std(n-ratio*den,ddof=1)/(np.sqrt(len(n))*den.mean())
        upper=np.sqrt(ratio+1.96*se)
        print(f"{metric}_{src}: estimate={np.sqrt(ratio):.8f}, 95% upper={upper:.8f}",
              "max absolute output error",np.max(np.abs(estimate-target)))
print("Schema:",[(k,a[k].shape,str(a[k].dtype)) for k in a.files])
print("Finite:",all(np.isfinite(a[k]).all() for k in a.files))
print("Maximum parameter magnitude:",max(np.max(np.abs(a[k])) for k in a.files))
