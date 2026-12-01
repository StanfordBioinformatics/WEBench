# WHY: Compare weight distributions and head geometry without evaluating any network inputs.
import numpy as np
v = np.asarray(W["fc2_w"])
f = np.asarray(W["fc1_w"])
b = np.asarray(W["fc1_b"])
qs = [0,.05,.1,.25,.5,.75,.9,.95,1]
print("fc2 quantiles", qs)
print(np.round(np.quantile(v, qs, axis=1).T, 5))
print("fc2 mean positive / mean negative / top-16 mean / bottom-16 mean")
for j in range(12):
    s = np.sort(v[j])
    print(j, np.round([v[j,v[j]>0].mean(),v[j,v[j]<0].mean(),
                       s[-16:].mean(),s[:16].mean()],6))
print("fc1 row sum and norm quantiles:")
print(np.quantile(f.sum(axis=1),qs))
print(np.quantile(np.linalg.norm(f,axis=1),qs))
print("fc2 correlations:\n",np.round(np.corrcoef(v),3))
print("fc1 sum correlation with fc2 row:", np.round(
    [np.corrcoef(f.sum(axis=1),r)[0,1] for r in v],3))
print("fc1 rows: index, sum, norm, bias; then fc2 column")
for k in np.argsort(f.sum(axis=1)):
    print(k, round(f[k].sum(),3), round(np.linalg.norm(f[k]),3), round(b[k],3),
          np.round(v[:,k],3))
