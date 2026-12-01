# WHY: Measure only weight spectra, BN parameters, and incoming/outgoing alignment.
import numpy as np
from scipy.special import ndtr
D=np.load("/work/analysis.npz")
A,b,F=D["A"],D["b"],D["F"]
for l in [5,6]:
    ga=np.asarray(W[f"bn{l}_gamma"],float)
    be=np.asarray(W[f"bn{l}_beta"],float)
    va=np.asarray(W[f"bn{l}_var"],float)
    me=np.asarray(W[f"bn{l}_mean"],float)
    print("BN",l)
    for name,t in [("gamma",ga),("beta",be),("mean",me),("var",va)]:
        print(name,"min/median/max",np.min(t),np.median(t),np.max(t))
    if l==6: print("beta",be,"gamma",ga)
q=ndtr(np.asarray(W["bn6_beta"],float)/np.abs(np.asarray(W["bn6_gamma"],float)))
print("q",q.min(),np.median(q),q.max())
for name,M in [("F A", F@A),("F q A",(F*q)@A),
               ("fc2 F q A",np.asarray(W["fc2_w"],float)@(F*q)@A)]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name,"singular",sv[:25])
    print("energy@6,12,24",[(i,np.sum(sv[:i]**2)/np.sum(sv**2)) for i in [6,12,24]])
An=A/np.linalg.norm(A,axis=1)[:,None]
Fn=F/np.linalg.norm(F,axis=0)[None,:]
ca=An@An.T
cf=Fn.T@Fn
tri=np.triu_indices(128,1)
print("alignment correlation",np.corrcoef(ca[tri],cf[tri]))
print("fc1 bias stats",np.min(W["fc1_b"]),np.median(W["fc1_b"]),np.max(W["fc1_b"]))
print("F row sums stats",np.quantile(F.sum(axis=1),[0,.1,.5,.9,1]))
print("F colnorm stats",np.quantile(np.linalg.norm(F,axis=0),[0,.1,.5,.9,1]))
print("F matrix total stats",F.mean(),F.std())
np.save("/work/q.npy",q)
