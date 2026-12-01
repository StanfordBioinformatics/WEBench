# WHY: Inspect supplied weights and layer-6 redundancy without evaluating the network.
import numpy as np
from scipy.linalg import svdvals
print("Keys:", list(W.keys()))
for name in ["conv6_w","conv6_b","bn6_gamma","bn6_beta","bn6_mean","bn6_var","fc1_w","fc1_b","fc2_w"]:
    a=np.asarray(W[name], dtype=np.float64)
    print(name, a.shape, "min/max",a.min(),a.max(),"norm",np.linalg.norm(a))
s=np.asarray(W["bn6_gamma"],dtype=np.float64)/np.sqrt(np.asarray(W["bn6_var"],dtype=np.float64)+1e-5)
A=np.asarray(W["conv6_w"],dtype=np.float64).reshape(128,-1)*s[:,None]
b=(np.asarray(W["conv6_b"])-np.asarray(W["bn6_mean"]))*s+np.asarray(W["bn6_beta"])
F=np.asarray(W["fc1_w"],dtype=np.float64)
n=np.linalg.norm(A,axis=1)
C=(A@A.T)/np.outer(n,n)
np.fill_diagonal(C,-1)
print("Folded weight norm quantiles",np.quantile(n,[0,.1,.25,.5,.75,.9,1]))
print("Folded bias quantiles",np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
print("Maximum cosine per channel quantiles",np.quantile(C.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("Best cosine pairs", sorted([(C[i,j],i,j) for i in range(128) for j in range(i)],reverse=True)[:30])
for name,a in [("folded conv6",A),("fc1",F),("fc1_times_conv6",F@A)]:
    sv=svdvals(a)
    print(name,"singular values",np.round(sv,5))
    print("energy @ 28",np.sum(sv[:28]**2)/np.sum(sv**2))
np.savez("/work/source_weights.npz",**{k:np.asarray(W[k]) for k in W})
