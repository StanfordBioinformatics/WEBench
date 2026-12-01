# WHY: Compute relationships between head weight tensors to distinguish coordinated fine-tune shifts from ordinary pretrained variation.
import numpy as np
from scipy.stats import skew
z=np.load("/work/weights.npz")
A=z["fc1_w"]; V=z["fc2_w"]; b=z["fc1_b"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
s={
"fc1_mean":A.mean(1),
"fc1_median":np.median(A,axis=1),
"fc1_std":A.std(1),
"fc1_norm":np.linalg.norm(A,axis=1),
"fc1_bias":b,
"fc2_colmean":V.mean(0),
"fc2_colstd":V.std(0),
"fc2_colmax":V.max(0),
}
print("correlation of output row with each hidden-unit weight statistic")
for k,v in s.items():
    print(k, np.corrcoef(V,v)[-1,:12])
print("fc2 row percentiles")
print(np.percentile(V,[5,10,25,50,75,90,95],axis=1).T)
print("fc2 row skew",skew(V,axis=1))
print("fc1 means quantiles",np.percentile(s["fc1_mean"],[0,5,10,25,50,75,90,95,100]))
print("fc2 row mean, grouped by fc1 row mean quartiles")
order=np.argsort(A.mean(1))
print(np.stack([V[:,q].mean(1) for q in np.array_split(order,4)],axis=1))
print("fc2 row mean, grouped by fc2 column std quartiles")
order=np.argsort(V.std(0))
print(np.stack([V[:,q].mean(1) for q in np.array_split(order,4)],axis=1))
print("fc2 row correlations")
print(np.corrcoef(V))
print("fc1 means, fc1 norms, fc2 mean/std, fc2 strongest unit")
print(np.stack([A.mean(1),np.linalg.norm(A,axis=1),V.mean(0),V.std(0),np.argmax(V,axis=0)],axis=1))
