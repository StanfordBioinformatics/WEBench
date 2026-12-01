# WHY: Compare output-row statistics across head-coordinate subsets selected solely from weight norms and signs.
import numpy as np
D=np.load("/work/head.npz"); F=D["F"]; U=D["U"]; v=D["v"]
metrics={
    "fc1_norm":np.linalg.norm(U,axis=1),
    "fc1_mean":U.mean(axis=1),
    "fc1_positive_sum":np.maximum(U,0).sum(axis=1),
    "fc2_col_std":F.std(axis=0),
    "fc2_col_norm":np.linalg.norm(F,axis=0),
}
print("Per-class weight quantiles:")
print(np.round(np.quantile(F,[0,.05,.25,.5,.75,.95,1],axis=1).T,4))
for name,z in metrics.items():
    print("\n",name,"quantiles",np.round(np.quantile(z,[0,.25,.5,.75,1]),4))
    for part in [0,1,2,3]:
        inds=np.argsort(z)[part*32:(part+1)*32]
        print("quartile",part,"row means",np.round(F[:,inds].mean(axis=1),4))
print("\nHead-coordinate statistics (index, fc1 mean, fc1 norm, bias, fc2 std, fc2 mean):")
for j in np.argsort(metrics["fc1_mean"]):
    print(j, *np.round([U[j].mean(),np.linalg.norm(U[j]),v[j],F[:,j].std(),F[:,j].mean()],4))
