# WHY: Compare head and fc1 weight geometry to inform a weight-only analytic transformation.
import numpy as np
A=np.asarray(W["fc2_w"],dtype=float)
B=np.asarray(W["fc1_w"],dtype=float)
a=np.asarray(W["fc2_b"],dtype=float)
b=np.asarray(W["fc1_b"],dtype=float)
Ac=A-A.mean(axis=0)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("head column mean quantiles",np.quantile(A.mean(axis=0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row sum quantiles",np.quantile(B.sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norm quantiles",np.quantile(np.linalg.norm(B,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 singular values",np.linalg.svd(B,compute_uv=False))
print("fc1 bias quantiles",np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
print("head column rms quantiles",np.quantile(np.linalg.norm(Ac,axis=0),[0,.1,.25,.5,.75,.9,1]))
stats=np.stack([np.linalg.norm(Ac,axis=0),np.linalg.norm(B,axis=1),B.sum(axis=1),b,A.mean(axis=0)],axis=1)
print("column stats correlations [head norm,fc1 norm,fc1 sum,fc1 bias,head mean]:\n",np.corrcoef(stats.T))
print("column stats:\n",np.c_[np.arange(128),stats])
C1=B@B.T
C2=Ac.T@Ac
tri=np.triu_indices(128,1)
print("offdiagonal Gram correlation",np.corrcoef(C1[tri],C2[tri])[0,1])
print("Gram relative residual",np.linalg.norm(C1-C2)/np.linalg.norm(C1))
U,s,Vt=np.linalg.svd(Ac,full_matrices=False)
print("fc1 energy by head singular direction",np.diag(Vt@C1@Vt.T))
print("head singular values squared",s*s)
groups=[[2,4,5,6],[0,1,3,7],[11,12,14,15,16,19],[8,9,10,13,17,18]]
M=np.zeros((4,20))
for i,g in enumerate(groups): M[i,g]=1/len(g)
H=M@Ac
print("group coefficients in head left singular basis:\n",M@U[:,:19])
print("group squared energy by singular direction:\n",(M@U[:,:19]*s[:19])**2)
