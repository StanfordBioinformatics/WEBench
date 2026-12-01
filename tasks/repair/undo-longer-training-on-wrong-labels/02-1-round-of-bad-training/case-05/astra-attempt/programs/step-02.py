# WHY: Measure head-weight moments and correlations that may expose the fine-tune's shared update directions.
import numpy as np
z=np.load("/work/source_weights.npz")
A=z["fc1_w"]; b=z["fc1_b"]; B=z["fc2_w"]; c=z["fc2_b"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 rows: index, mean, std, min, max, bias, quantiles")
for j in range(12):
    print(j, B[j].mean(),B[j].std(),B[j].min(),B[j].max(),c[j],np.quantile(B[j],[.1,.25,.5,.75,.9]))
print("fc2 row correlations\n",np.corrcoef(B))
print("fc2 singular values",np.linalg.svd(B-B.mean(0),compute_uv=False))
print("fc1 row mean quantiles",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 col mean quantiles",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row std quantiles",np.quantile(A.std(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False)[:24])
print("fc2 corr with fc1 row mean",np.corrcoef(np.vstack([B,A.mean(1)]))[-1,:-1])
print("fc2 corr with fc1 row std",np.corrcoef(np.vstack([B,A.std(1)]))[-1,:-1])
print("fc2 corr with fc1 bias",np.corrcoef(np.vstack([B,b]))[-1,:-1])
print("fc1 row mean-bias corr",np.corrcoef(A.mean(1),b))
print("head row-mean cross products", B@A.mean(1))
print("fc2 column mean quantiles",np.quantile(B.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 column means", A.mean(0))
