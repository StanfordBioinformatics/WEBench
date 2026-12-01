# WHY: Compare output-weight shifts across head-unit weight profiles, using weights only.
import numpy as np
w=np.load("/work/weights.npz")
a=w["fc2_w"]; f=w["fc1_w"]; b=w["fc1_b"]
np.set_printoptions(precision=4, suppress=True, linewidth=150)
features = {
    "fc1_row_mean": f.mean(1),
    "fc1_row_norm": np.linalg.norm(f,axis=1),
    "fc1_bias": b,
    "fc2_col_norm": np.linalg.norm(a-a.mean(0),axis=0),
}
print("fc1 row mean quantiles", np.quantile(f.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norm quantiles", np.quantile(np.linalg.norm(f,axis=1),[0,.1,.25,.5,.75,.9,1]))
for name, v in features.items():
    ix=np.argsort(v)
    print("\n",name)
    print("row means for four coordinate quartiles")
    print(np.stack([a[:,inds].mean(1) for inds in np.array_split(ix,4)],1))
    print("correlation:", np.array([np.corrcoef(v,r)[0,1] for r in a]))
print("\nfc2 row cosine similarities")
print((a@a.T)/np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(a,axis=1)))
print("fc1 singular values:",np.linalg.svd(f,compute_uv=False)[:12])
print("fc2 singular values:",np.linalg.svd(a,compute_uv=False))
print("fc2 row sums at most positive fc1 row means")
print(np.c_[np.arange(12), a[:,np.argsort(f.mean(1))[-64:]].mean(1)])
