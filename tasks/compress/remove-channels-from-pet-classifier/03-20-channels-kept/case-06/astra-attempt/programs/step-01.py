# WHY: Inspect supplied weights and weight-only redundancy in layer 6 and fc1.
import numpy as np
from scipy.linalg import svdvals
print(type(W))
print(list(W.keys()))
eps=1e-5
w=np.asarray(W["conv6_w"],dtype=np.float64).reshape(128,-1)
s=np.asarray(W["bn6_gamma"],dtype=np.float64)/np.sqrt(np.asarray(W["bn6_var"],dtype=np.float64)+eps)
v=s[:,None]*w
b=s*(np.asarray(W["conv6_b"])-np.asarray(W["bn6_mean"]))+np.asarray(W["bn6_beta"])
f=np.asarray(W["fc1_w"],dtype=np.float64)
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
for name, arr in [("bn6_gamma",W["bn6_gamma"]),("bn6_beta",W["bn6_beta"]),("bn6_mean",W["bn6_mean"]),("bn6_var",W["bn6_var"]),("folded_bias",b),("filter_norm",np.linalg.norm(v,axis=1)),("fc1_colnorm",np.linalg.norm(f,axis=0)),("fc1_bias",W["fc1_b"])]:
    print(name, "min/quantiles/max",np.quantile(arr,[0,.1,.25,.5,.75,.9,1]))
for name,arr in [("conv6",v),("fc1",f)]:
    ss=svdvals(arr)
    print(name, "singular values", np.round(ss,4))
    print("energy at 10/20/30/40/60", np.cumsum(ss**2)[[9,19,29,39,59]]/np.sum(ss**2))
u=v/np.linalg.norm(v,axis=1)[:,None]
co=u@u.T
np.fill_diagonal(co,-2)
print("nearest filter cosines",np.quantile(co.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("filter biases", np.round(b,3))
