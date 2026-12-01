# WHY: Inspect only supplied weight statistics to identify row-constant drift and low-rank structure.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("keys", list(W.keys()))
for name in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]:
    a=np.asarray(W[name])
    print(name, a.shape, "mean/std/min/max", a.mean(), a.std(), a.min(), a.max())
a=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
print("fc1 row means quantiles", np.quantile(a.mean(1), [0,.05,.25,.5,.75,.95,1]))
print("fc1 centered row norms quantiles", np.quantile(np.linalg.norm(a-a.mean(1,keepdims=True),axis=1),[0,.05,.25,.5,.75,.95,1]))
print("fc1 mean-bias corr",np.corrcoef(a.mean(1),b))
print("fc1 singular values",np.linalg.svd(a,compute_uv=False)[:24])
print("fc1 row-centered singular values",np.linalg.svd(a-a.mean(1,keepdims=True),compute_uv=False)[:24])
c=np.asarray(W["fc2_w"]); d=np.asarray(W["fc2_b"])
print("fc2 row means",c.mean(1))
print("fc2 row stds",c.std(1))
print("fc2 biases",d)
print("fc2 singular values",np.linalg.svd(c,compute_uv=False))
print("mislabel",np.asarray(W["mislabel_matrix"]))
