# WHY: Inspect supplied arrays and raw device statistics without running a network or fitting to labels.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print("keys", list(W.keys()))
for k in ("W1","b1","W2","b2","W3","b3"):
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "mean/std", (a.mean(),a.std()),
          "norm", np.linalg.norm(a))
np.savez("/work/source_copy.npz", **{k:np.asarray(W[k]) for k in ("W1","b1","W2","b2","W3","b3")})
x=np.asarray(W["fewshot_x"]); y=np.asarray(W["fewshot_y"])
np.save("/work/fewshot_x.npy",x)
np.save("/work/fewshot_y.npy",y)
hr=x[:,:48]*15+70
steps=np.expm1(3*x[:,48:])
print("HR percentiles", np.percentile(hr,[0,1,5,10,25,50,75,90,95,99,100]))
print("steps percentiles", np.percentile(steps,[0,1,5,10,25,50,75,90,95,99,100]))
v,c=np.unique(hr.round(6),return_counts=True)
ix=np.argsort(c)[-20:][::-1]
print("most common HR values",list(zip(v[ix],c[ix])))
print("same consecutive HR fraction",np.mean(np.abs(np.diff(hr,axis=1))<1e-5))
print("per-window HR means",np.round(hr.mean(1),1))
print("per-window step means",np.round(steps.mean(1),1))
print("source weight block norms",np.linalg.norm(W["W1"][:,:48]),np.linalg.norm(W["W1"][:,48:]))
print("first-layer row sums HR percentiles",np.percentile(W["W1"][:,:48].sum(1),[0,10,25,50,75,90,100]))
print("first-layer row sums steps percentiles",np.percentile(W["W1"][:,48:].sum(1),[0,10,25,50,75,90,100]))
