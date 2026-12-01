# WHY: Inspect supplied weight statistics and available array names, without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for key in W.keys():
    a=np.asarray(W[key])
    print(key, a.shape, "min/max",float(a.min()),float(a.max()),
          "mean/std",float(a.mean()),float(a.std()))
np.savez('/work/source_weights.npz', **{k:np.asarray(W[k]) for k in W.keys()})
a=np.asarray(W['fc1_w']); b=np.asarray(W['fc1_b'])
c=np.asarray(W['fc2_w']); d=np.asarray(W['fc2_b'])
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("fc2 row mean/std/min/max/norm")
print(np.array([[row.mean(),row.std(),row.min(),row.max(),np.linalg.norm(row)] for row in c]))
print("fc2_b",d)
print("fc1 rowmean quantiles",np.quantile(a.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 colmean quantiles",np.quantile(a.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias",b)
print("fc2 row Gram:\n", c@c.T)
