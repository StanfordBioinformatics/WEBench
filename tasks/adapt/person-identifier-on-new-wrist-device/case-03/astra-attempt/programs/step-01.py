# WHY: Inspect source weights and label-free input summaries without evaluating a network.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print("arrays", [(k, np.shape(v), str(np.asarray(v).dtype)) for k,v in W.items()])
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in ["W1","b1","W2","b2","W3","b3"]})
X = np.asarray(W["fewshot_x"])
np.save("/work/fewshot_x.npy", X)
np.save("/work/fewshot_y.npy", np.asarray(W["fewshot_y"]))
for k in ["W1","b1","W2","b2","W3","b3"]:
    a=np.asarray(W[k])
    print(k, "range", (a.min(),a.max()), "mean/std", (a.mean(),a.std()), "norm",np.linalg.norm(a))
hr=15*X[:,:48]+70
steps=np.expm1(3*X[:,48:])
for name,a in [("HR",hr),("steps",steps)]:
    print(name, "quantiles", np.quantile(a,[0,.01,.05,.1,.25,.5,.75,.9,.95,.99,1]))
    print(name, "window means", np.round(a.mean(1),2))
    print(name, "within-window std quantiles",np.quantile(a.std(1),[0,.25,.5,.75,1]))
u,c=np.unique(np.round(hr,4),return_counts=True)
inds=np.argsort(c)[-20:][::-1]
print("HR most frequent",list(zip(u[inds],c[inds])))
print("HR equal consecutive fraction",np.mean(hr[:,1:]==hr[:,:-1]))
A=np.asarray(W["W1"])
print("first-layer channel norm",np.linalg.norm(A[:,:48]),np.linalg.norm(A[:,48:]))
print("W1 singular values",np.linalg.svd(A,compute_uv=False)[:25])
print("W1 HR column mean",np.round(A[:,:48].mean(0),4))
print("W1 step column mean",np.round(A[:,48:].mean(0),4))
for name,a in [("HR",A[:,:48]),("steps",A[:,48:])]:
    print(name,"row sums q",np.quantile(a.sum(1),[0,.1,.25,.5,.75,.9,1]))
    print(name,"constant-energy fraction",np.linalg.norm(a.mean(1)*np.sqrt(48))**2/np.linalg.norm(a)**2)
    print(name,"column norms",np.round(np.linalg.norm(a,axis=0),3))
print("bias3",W["b3"])
