# WHY: Analyze weight-only linear and quadratic structure, including opposing filters and downstream cancellation.
import numpy as np
from scipy.special import ndtr
d=np.load("/work/folded.npz")
A,b,F,f=[d[k] for k in ["A","b","F","f"]]
gamma=np.asarray(W["bn6_gamma"],dtype=np.float64)
beta=np.asarray(W["bn6_beta"],dtype=np.float64)
n=np.linalg.norm(A,axis=1)
C=A@A.T/(n[:,None]*n[None,:])
np.fill_diagonal(C,0)
print("minimum cosine quantiles",np.quantile(C.min(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("F column sums norm",np.linalg.norm(F@np.ones(128)),"F norm",np.linalg.norm(F))
print("F columns mean range",np.min(F.mean(axis=0)),np.max(F.mean(axis=0)))
print("F row means quantiles",np.quantile(F.mean(axis=1),[0,.1,.5,.9,1]))
print("BN5 gamma",np.quantile(W["bn5_gamma"],[0,.1,.5,.9,1]))
print("BN5 beta",np.quantile(W["bn5_beta"],[0,.1,.5,.9,1]))
print("BN6 beta/gamma",np.quantile(beta/gamma,[0,.1,.5,.9,1]))
G=A/n[:,None]
H=F*n[None,:]
K=G@G.T
J=H.T@H
for power in [0,1,2,3,4,5,6]:
    print("weight tensor order",power,"squared norm",np.sum(J*K**power))
slope=ndtr(beta/np.abs(gamma))
M=(F*slope)@A
u,s,v=np.linalg.svd(M,full_matrices=False)
print("affine product energy fractions",[(k,float(np.sum(s[:k]**2)/np.sum(s**2))) for k in [8,12,14,16,24,32]])
# Compare directions of the outgoing weights for similar and opposing incoming filters.
CF=(F.T@F)/np.outer(np.linalg.norm(F,axis=0),np.linalg.norm(F,axis=0))
mask=np.triu(np.ones((128,128),dtype=bool),1)
print("incoming/outgoing cosine correlation",np.corrcoef(C[mask],CF[mask])[0,1])
for rng in [(-1,-.5),(-.5,-.2),(-.2,.2),(.2,.5),(.5,1)]:
    ix=mask&(C>=rng[0])&(C<rng[1])
    print("cosine bin",rng,"count",ix.sum(),"outgoing mean",CF[ix].mean())
print("fc2 singular values",np.linalg.svd(W["fc2_w"],compute_uv=False))
np.savez("/work/weight_analysis.npz",slope=slope,affine_u=u,affine_s=s,affine_v=v)
