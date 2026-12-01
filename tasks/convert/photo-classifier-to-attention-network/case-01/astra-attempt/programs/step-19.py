# WHY: Solve a regularized least-squares problem between source bias tensors and the synthesized positional weight operator.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'
import numpy as np
from scipy.linalg import cho_factor,cho_solve
s=np.load('/work/state_design.npz'); a=np.load('/work/first_attention_refined.npz')
m=np.load('/work/meta_final.npz')
L=s['L'].astype(float); R=a['Rmix']; B=a['Blin']; h=s['hout'].astype(float)
Ag=np.concatenate([np.eye(64)[None],s['attention']],axis=0)
M=np.array([L+B@R]+[L@K for K in s['K']])
rr,cc=np.mgrid[:8,:8]; r=rr.ravel()-3.5; c=cc.ravel()-3.5
Bpos=np.c_[np.ones(64),r,c,r*r-5.25,c*c-5.25]
Q,_=np.linalg.qr(Bpos)
perp=np.eye(64)-Q@Q.T
target=perp@m['bias'].T
F=sum(np.kron(perp@Ag[g],M[g]*h[:,None]) for g in range(5))
y=(target*h[None,:]).ravel()
normal=F.T@F; rhs=F.T@y
ridge=1e-4*np.trace(normal)/normal.shape[0]
for _ in range(10):
    chol=cho_factor(normal+ridge*np.eye(len(normal)),check_finite=False)
    beta=cho_solve(chol,rhs,check_finite=False).reshape(64,38)
    rms=np.sqrt(np.mean(np.sum(beta*beta,axis=1)))
    if rms<=20: break
    ridge*=4
del F,normal,chol
bias_latent=sum(Ag[g]@beta@M[g].T for g in range(5))
coef=np.linalg.lstsq(Bpos,m['bias'].T-bias_latent,rcond=None)[0]
error=m['bias'].T-(Bpos@coef+bias_latent)
print('embedding correction RMS norm',rms,'maximum token norm',np.linalg.norm(beta,axis=1).max())
print('bias residual RMS before/after',np.sqrt(np.mean(target**2)),np.sqrt(np.mean(error**2)))
print('readout-weighted bias residual RMS',np.sqrt(np.mean((error*h)**2)))
np.savez('/work/position_final.npz',beta=beta,coef=coef,Bpos=Bpos,bias_latent=bias_latent,
         residual=error,ridge=np.array(ridge))
