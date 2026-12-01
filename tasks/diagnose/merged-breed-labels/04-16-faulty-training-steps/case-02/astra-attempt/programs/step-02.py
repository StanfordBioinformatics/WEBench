# WHY: Compare output-weight distributions using weight-derived hidden-unit statistics only.
import numpy as np
d=np.load("/work/head.npz")
A=d["fc1_w"]; b=d["fc1_b"]; V=d["fc2_w"]
metrics={
    "fc1_mean": A.mean(1),
    "fc1_norm": np.linalg.norm(A,axis=1),
    "fc1_bias": b,
    "fc2_norm": np.linalg.norm(V,axis=0),
    "fc2_std": V.std(0),
    "fc2_mean": V.mean(0),
}
print("hidden-unit metric quantiles")
for name,v in metrics.items():
    print(name,np.round(np.quantile(v,[0,.1,.25,.5,.75,.9,1]),4))
print("output row quantiles at 0,.1,.25,.5,.75,.9,1")
print(np.round(np.quantile(V,[0,.1,.25,.5,.75,.9,1],axis=1).T,4))
for name,v in metrics.items():
    order=np.argsort(v)
    print(name,"row means in four sorted quarters")
    print(np.round(np.array([V[:,ix].mean(1) for ix in np.array_split(order,4)]).T,4))
print("unit index, fc1 mean/norm/bias, fc2 mean/std:")
for i in np.argsort(A.mean(1)):
    print(i,*[round(float(metrics[n][i]),4) for n in metrics])
