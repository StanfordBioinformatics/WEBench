# WHY: Inspect supplied weights and head statistics to characterize the fine-tune damage, without running the network.
import numpy as np
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", np.min(a), np.max(a), "mean/std", np.mean(a),np.std(a))
np.savez('/work/source_weights.npz', **{k:np.asarray(W[k]) for k in W})
A=np.asarray(W['fc1_w']); b=np.asarray(W['fc1_b'])
B=np.asarray(W['fc2_w']); c=np.asarray(W['fc2_b'])
print("fc1 singular",np.linalg.svd(A,compute_uv=False)[:25])
print("fc1 rownorm summary", np.percentile(np.linalg.norm(A,axis=1),[0,10,25,50,75,90,100]))
print("fc2 row stats: index,bias,mean,std,norm,quantiles")
for j in range(12):
    print(j, c[j],B[j].mean(),B[j].std(),np.linalg.norm(B[j]),np.round(np.percentile(B[j],[0,10,25,50,75,90,100]),5))
print("fc2 covariance")
print(np.round(np.cov(B),4))
print("fc1 biases",np.round(b,4))
