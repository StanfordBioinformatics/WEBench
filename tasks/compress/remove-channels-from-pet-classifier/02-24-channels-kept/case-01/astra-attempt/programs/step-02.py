# WHY: Measure weight alignment, effective linear-map rank, and stored BN parameters; no network is evaluated.
import numpy as np
from scipy.linalg import svdvals
W=np.load("/work/source_weights.npz")
gam=W["bn6_gamma"].astype(float); beta=W["bn6_beta"].astype(float)
s=gam/np.sqrt(W["bn6_var"]+1e-5)
A=(W["conv6_w"]*s[:,None,None,None]).reshape(128,-1)
b=(W["conv6_b"]-W["bn6_mean"])*s+beta
F=W["fc1_w"].astype(float); G=W["fc2_w"].astype(float)
for key in ["bn5_gamma","bn5_beta","bn5_mean","bn5_var","bn6_gamma","bn6_beta","bn6_mean","bn6_var"]:
    print(key,np.round(np.quantile(W[key],[0,.1,.25,.5,.75,.9,1]),4))
print("beta6 / gamma6",np.quantile(beta/gam,[0,.1,.25,.5,.75,.9,1]))
print("fc1 col norm",np.quantile(np.linalg.norm(F,axis=0),[0,.1,.5,.9,1]))
print("fc1 row sums",np.quantile(F.sum(axis=1),[0,.1,.5,.9,1]))
print("fc2 sv",svdvals(G))
C=A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1))
D=F.T@F/np.outer(np.linalg.norm(F,axis=0),np.linalg.norm(F,axis=0))
ii,jj=np.triu_indices(128,1)
print("corr between conv row / fc column cosines",np.corrcoef(C[ii,jj],D[ii,jj]))
print("conv pair cosines",np.quantile(C[ii,jj],[0,.05,.25,.5,.75,.95,1]))
print("fc1 pair cosines",np.quantile(D[ii,jj],[0,.05,.25,.5,.75,.95,1]))
for label,M in [("conv6",A),("fc1",F),("fc1@conv6",F@A),("fc2@fc1@conv6",G@F@A)]:
    sv=svdvals(M)
    print(label,"sv",np.round(sv[:30],3),"energy ranks 8,12,16,24",[(k,round((sv[:k]**2).sum()/(sv**2).sum(),5)) for k in [8,12,16,24]])
# Align BN-normalized kernels with fc1 columns in their leading right/left spaces.
for rank in [8,12,16,24]:
    u,_,_=np.linalg.svd(A,full_matrices=False)
    _,_,v=np.linalg.svd(F,full_matrices=False)
    print("principal-angle cos",rank,np.round(svdvals(v[:rank]@u[:,:rank]),3))
print("BN6 gamma",np.round(gam,3))
print("BN6 beta",np.round(beta,3))
