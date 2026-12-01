# WHY: Inspect supplied weights and their algebraic redundancy; no network is run.
import numpy as np
from scipy.linalg import svdvals
print(type(W), list(W.keys()))
for key in ["conv6_w","conv6_b","bn6_gamma","bn6_beta","bn6_mean","bn6_var","fc1_w","fc1_b","fc2_w","fc2_b"]:
    a=np.asarray(W[key],dtype=np.float64)
    print(key,a.shape,"min/max",a.min(),a.max(),"mean/std",a.mean(),a.std())
scale=np.asarray(W["bn6_gamma"],float)/np.sqrt(np.asarray(W["bn6_var"],float)+1e-5)
F=np.asarray(W["conv6_w"],float).reshape(128,-1)*scale[:,None]
b=scale*(W["conv6_b"]-W["bn6_mean"])+W["bn6_beta"]
A=np.asarray(W["fc1_w"],float)
np.savez("/work/folded.npz",F=F,b=b,A=A,a=W["fc1_b"],B=W["fc2_w"],c=W["fc2_b"])
for name,M in [("folded filters",F),("affine filters",np.column_stack([F,b])),("fc1",A),("fc2",W["fc2_w"]),("fc1*filters",A@F)]:
    s=svdvals(M)
    print(name,"singular values:",np.round(s,5))
    print("energy k=12",sum(s[:12]**2)/sum(s**2))
N=F/np.linalg.norm(F,axis=1)[:,None]
C=N@N.T
np.fill_diagonal(C,0)
print("closest positive cosine quantiles",np.quantile(C.max(1),[0,.1,.25,.5,.75,.9,1]))
print("closest absolute cosine quantiles",np.quantile(abs(C).max(1),[0,.1,.25,.5,.75,.9,1]))
print("folded bias quantiles",np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
print("scale quantiles",np.quantile(scale,[0,.1,.25,.5,.75,.9,1]))
