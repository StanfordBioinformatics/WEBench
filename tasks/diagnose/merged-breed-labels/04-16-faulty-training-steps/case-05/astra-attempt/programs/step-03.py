# WHY: Compare head weight tensors and weight-derived directions, without computing activations.
import numpy as np
from scipy.stats import pearsonr
v=np.asarray(W["fc2_w"]); u=np.asarray(W["fc1_w"])
b=np.asarray(W["fc1_b"])
features={
    "fc1_row_mean":u.mean(1),
    "fc1_row_norm":np.linalg.norm(u,axis=1),
    "fc1_bias":b,
    "fc2_col_std":v.std(0),
    "fc2_col_mean":v.mean(0),
    "fc1_positive_mass":np.maximum(u,0).sum(1)
}
print("Profiles: quantiles and correlation with output rows")
for name,z in features.items():
    print(name,"q",np.round(np.quantile(z,[0,.1,.25,.5,.75,.9,1]),5))
    print("corr",np.round([pearsonr(z,r).statistic for r in v],3))
    order=np.argsort(z)
    print("quartile output means (rows = output labels)")
    print(np.round(np.stack([v[:,i].mean(1) for i in np.array_split(order,4)],1),5))
print("Output row cosines:")
print(np.round(v@v.T/np.outer(np.linalg.norm(v,axis=1),np.linalg.norm(v,axis=1)),3))
print("fc1 column mean:",np.quantile(u.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 singular values:",np.round(np.linalg.svd(u,compute_uv=False)[:20],4))
