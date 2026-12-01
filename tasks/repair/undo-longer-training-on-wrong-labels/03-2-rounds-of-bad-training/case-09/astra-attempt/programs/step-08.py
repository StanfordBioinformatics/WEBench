# WHY: Measure a fault-contrast correction orthogonal to all six retained label-group directions.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
a=A[:,:128]; b=B[:,:128]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[[0],[1],[3],[6],[4,5,9,11],[2,7,8,10]]
C=np.zeros((12,6))
for k,g in enumerate(groups): C[g,k]=1/len(g)
C-=C.mean(0)
Q=np.zeros((12,2))
Q[4,0]=1; Q[[5,9,11],0]=-1/3
Q[8,1]=1; Q[[2,7,10],1]=-1/3
F=b.T@Q
N=np.column_stack((np.ones(128),b.T@C))
Fp=F-N@np.linalg.lstsq(N,F,rcond=None)[0]
coef=np.linalg.lstsq(Fp,a.mean(1),rcond=None)[0]
bcoef=np.linalg.lstsq(Fp,A[:,-1],rcond=None)[0]
delta=Fp@coef
print("coefficients",coef,"bias coefficients",bcoef)
print("removed row-mean std",np.std(delta),"max absolute",np.max(abs(delta)))
print("left vectors norms",np.linalg.norm(Fp,axis=0))
print("group protection residual",np.linalg.norm(N.T@Fp))
print("original vs corrected class-wise weight-product means")
print("original",b@a.mean(1))
print("full correction",b@(a.mean(1)-delta))
print("70 percent correction",b@(a.mean(1)-0.7*delta))
print("first-layer bias correction norm",np.linalg.norm(Fp@bcoef))
print("A row means original vs fully corrected quantiles")
for y in [a.mean(1),a.mean(1)-delta]:
 print(np.percentile(y,[0,5,10,25,50,75,90,95,100]))
# Decompose the measured correlation between spectral and residual weight subspaces.
u,s,v=np.linalg.svd(a-a.mean(1,keepdims=True),full_matrices=False)
for r in [6,8,12]:
 p=u[:,:r]@u[:,:r].T
 print("rank",r,"F-Amean covariance in signal",F.T@p@a.mean(1),
       "in residual",F.T@(np.eye(128)-p)@a.mean(1))
np.savez("/work/protected_contrasts.npz",F=Fp,coef=coef,bcoef=bcoef,C=C,Q=Q)
