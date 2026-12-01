# WHY: Compare weight-only hidden-unit summaries with output-row statistics, separating weak and strong head connections.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
a=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); v=np.asarray(W["fc2_w"])
features={
    "fc1_mean":a.mean(1),
    "fc1_norm":np.linalg.norm(a,axis=1),
    "fc1_bias":b,
    "fc2_col_mean":v.mean(0),
    "fc2_col_std":v.std(0),
    "fc2_col_norm":np.linalg.norm(v,axis=0),
    "fc1_possum":np.maximum(a,0).sum(1),
}
print("Feature quantiles:")
for k,x in features.items():
    print(k,np.quantile(x,[0,.1,.25,.5,.75,.9,1]))
print("Row means by feature quartiles, and correlations with each feature:")
for k,x in features.items():
    order=np.argsort(x)
    print(k)
    print("means", np.array([v[:,s].mean(1) for s in np.array_split(order,4)]).T)
    print("corr", np.array([np.corrcoef(x, v[j])[0,1] for j in range(12)]))
print("Hidden-unit summaries sorted by fc1 mean:")
for i in np.argsort(features["fc1_mean"]):
    print(i, *[round(features[k][i],5) for k in ["fc1_mean","fc1_norm","fc1_bias","fc2_col_mean","fc2_col_std"]])
print("Per-output largest weights:",np.sort(v,axis=1)[:,-12:])
