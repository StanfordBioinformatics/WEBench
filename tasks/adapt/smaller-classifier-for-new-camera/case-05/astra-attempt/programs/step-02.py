# WHY: Measure weight-space redundancy and spatial structure to guide compression.
import numpy as np
S = np.load("/work/source_weights.npz")
np.set_printoptions(precision=3, suppress=True, linewidth=150)
for i in range(1,7):
    w,b = S[f"conv{i}_w"],S[f"conv{i}_b"]
    a=w.reshape(len(w),-1)
    sv=np.linalg.svd(a,compute_uv=False)
    e=np.cumsum(sv**2)/np.sum(sv**2)
    n=np.linalg.norm(a,axis=1)
    cosine=(a@a.T)/np.outer(n,n)
    np.fill_diagonal(cosine,-np.inf)
    print("\nconv",i, "rank-energy",[(k,round(e[min(k,len(e))-1],3)) for k in [8,16,32,64]])
    print("nearest row cosine quantiles",np.quantile(cosine.max(axis=1),[0,.25,.5,.75,1]))
    print("spatial rms", np.sqrt(np.mean(w*w,axis=(0,1))))
    print("spatial mean", np.mean(w,axis=(0,1)))
    print("row sum quantiles",np.quantile(a.sum(axis=1),[0,.25,.5,.75,1]))
    print("row norm quantiles",np.quantile(n,[0,.25,.5,.75,1]))
    print("b/n quantiles",np.quantile(b/n,[0,.25,.5,.75,1]))
a=S["fc1_w"]
print("\nfc1 row sums",np.quantile(a.sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 rows positive sum",np.quantile(np.maximum(a,0).sum(axis=1),[0,.25,.5,.75,1]))
print("fc2 row sums",S["fc2_w"].sum(axis=1))
print("fc2 biases",S["fc2_b"])
print("conv1 RGB DC weights and biases")
print(np.c_[S["conv1_w"].sum(axis=(2,3)),S["conv1_b"]])
