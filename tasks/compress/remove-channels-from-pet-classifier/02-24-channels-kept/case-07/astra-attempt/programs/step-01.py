# WHY: Inspect weight-only structure and redundancy before choosing a compression design.
import numpy as np
from scipy.linalg import svdvals
print(type(W))
print(list(W.keys()))
w = np.asarray(W["conv6_w"], dtype=np.float64).reshape(128, -1)
s = np.asarray(W["bn6_gamma"], dtype=np.float64)/np.sqrt(np.asarray(W["bn6_var"], dtype=np.float64)+1e-5)
b = s*(np.asarray(W["conv6_b"])-np.asarray(W["bn6_mean"]))+np.asarray(W["bn6_beta"])
v = w*s[:,None]
f = np.asarray(W["fc1_w"], dtype=np.float64)
np.savez("/work/source_weights.npz", **{k: np.asarray(x) for k,x in W.items()})
for name,a in [("folded conv6",v),("conv6 bias",b),("fc1",f),("fc1 bias",np.asarray(W["fc1_b"])),("bn6 gamma",s),("bn6 mean",np.asarray(W["bn6_mean"])),("bn6 var",np.asarray(W["bn6_var"]))]:
    print(name,a.shape,"min/max/mean/std",a.min(),a.max(),a.mean(),a.std())
for name,a in [("folded conv6",v),("fc1",f),("augmented conv6", np.c_[v,b])]:
    sv=svdvals(a)
    print(name,"singular values",sv)
    print("energy ranks",[(r, np.sum(sv[:r]**2)/np.sum(sv**2)) for r in [12,16,24,32,48,64,96]])
vn = v / np.linalg.norm(v,axis=1,keepdims=True)
c=vn@vn.T
np.fill_diagonal(c,-np.inf)
print("closest cosine quantiles",np.quantile(c.max(1),[0,.1,.25,.5,.75,.9,1]))
print("closest pairs", sorted([(float(c[i,j]),i,j) for i in range(128) for j in range(i)],reverse=True)[:35])
print("conv norms", np.linalg.norm(v,axis=1))
print("fc column norms",np.linalg.norm(f,axis=0))
print("folded biases", b)
