# WHY: Analyze only weight products, correlations, and stored BN parameters.
import numpy as np
from scipy.special import ndtr
D=np.load("/work/folded.npz"); W=np.load("/work/weights.npz")
A,b,F=D["A"],D["b"],D["F"]
def spec(name,M):
    s=np.linalg.svd(M,compute_uv=False)
    print(name, "norm",np.linalg.norm(M),"sv",np.round(s[:40],4))
    print("energy",[(k,round(float(np.sum(s[:k]**2)/np.sum(s**2)),5)) for k in [5,10,16,20,30,40]])
spec("F A",F@A)
spec("F sum_spatial(A)", F@A.reshape(128,128,7).sum(2))
spec("FC2 F A",W["fc2_w"]@F@A)
print("BN5 gamma",np.round(W["bn5_gamma"],3))
print("BN5 beta",np.round(W["bn5_beta"],3))
print("BN6 beta",np.round(W["bn6_beta"],3))
print("FC1 bias quantiles",np.quantile(W["fc1_b"],[0,.1,.5,.9,1]))
na=np.linalg.norm(A,axis=1); nf=np.linalg.norm(F,axis=0)
CA=A@A.T/np.outer(na,na); CF=F.T@F/np.outer(nf,nf)
ix=np.triu_indices(128,1)
print("Correlation of pairwise incoming/outgoing cosine:",np.corrcoef(CA[ix],CF[ix])[0,1])
for lo,hi in [(-1,-.6),(-.6,-.3),(-.3,0),(0,.3),(.3,.6),(.6,1)]:
    m=(CA[ix]>=lo)&(CA[ix]<hi)
    print("Incoming cosine",lo,hi,"count",m.sum(),"outgoing mean/std",CF[ix][m].mean(),CF[ix][m].std())
print("FC1 sumcol norm",np.linalg.norm(F.sum(1)),"individual RSS",np.linalg.norm(F))
# Squared incoming Gram is a weight-only measure of even-direction tensor structure.
K=A@A.T
odd=np.sum((F.T@F)*K)
even=np.sum((F.T@F)*(K*K)/np.outer(na,na))
print("First/even weight-tensor squared norms:",odd,even)
print("FC2 centered singular values",np.round(np.linalg.svd(W["fc2_w"]-W["fc2_w"].mean(0),compute_uv=False),3))
