# WHY: Inspect supplied weight statistics and head geometry to identify structured relabelling damage.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("Arrays:", [(k, v.shape) for k,v in W.items()])
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=np.column_stack((W["fc2_w"],W["fc2_b"]))
print("mislabel_matrix:\n",W["mislabel_matrix"])
for name in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]:
    v=W[name]
    print(name,"min/max/mean/std/norm",v.min(),v.max(),v.mean(),v.std(),np.linalg.norm(v))
print("fc2 biases",W["fc2_b"])
print("fc2 row means",W["fc2_w"].mean(1))
print("fc2 row norms",np.linalg.norm(W["fc2_w"],axis=1))
print("fc2 row Gram:\n",W["fc2_w"]@W["fc2_w"].T)
for name,M in [("fc1",A),("fc2",B)]:
    s=np.linalg.svd(M,compute_uv=False)
    print(name,"singular values:",s[:30])
print("fc1 row means quantiles",np.quantile(W["fc1_w"].mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 column means quantiles",np.quantile(W["fc1_w"].mean(0),[0,.1,.25,.5,.75,.9,1]))
