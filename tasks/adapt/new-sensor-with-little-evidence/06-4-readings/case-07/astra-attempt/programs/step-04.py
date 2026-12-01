# WHY: Construct an analytic posterior-moment sensor correction, retaining the
# source classifier layers. All calculations concern matrices and moments.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
S=np.load('/work/source.npz')
M=np.load('/work/moments.npz')
D=np.load('/work/calibration_posterior.npz')
p=D['draws'].reshape(-1,6,4)
order=D['order']; N=len(p)
C=M['C']; mu=S['mu']; P=S['P']
A=np.zeros((N,12,12)); beta=np.zeros((N,12))
for b,(i,j) in enumerate(M['pairs']):
    c=np.exp(p[:,b,1])*np.cos(p[:,b,0])
    s=np.exp(p[:,b,1])*np.sin(p[:,b,0])
    A[:,i,i]=c; A[:,i,j]=-s
    A[:,j,i]=s; A[:,j,j]=c
    beta[:,i]=p[:,b,2]; beta[:,j]=p[:,b,3]
Abar=A.mean(axis=0)
means=np.einsum('sij,j->si',A,mu)+beta
newmu=means.mean(axis=0)
dm=means-newmu
within=np.einsum('sij,jk,slk->il',A,C,A,optimize=True)/N
between=dm.T@dm/N
V=within+between
H=np.linalg.solve(V,Abar@C).T
newP=P@H
R=C-H@V@H.T
R=(R+R.T)/2
Rz=P@R@P.T
out={k:np.array(S[k],dtype=np.float64) for k in
     ['mu','P','W1','b1','W2','b2','W3','b3']}
out['mu']=newmu
out['P']=newP
np.savez('/work/answer.npz',**out)
np.savez('/work/affine_candidate.npz',**out)
np.savez('/work/posterior_moments.npz',Abar=Abar,newmu=newmu,V=V,H=H,
         R=R,Rz=Rz,within=within,between=between)
# Matrix-identity check for the known-transformation limiting case.
At=A[0]
Ht=np.linalg.solve(At@C@At.T,At@C).T
print("known-calibration inverse identity error",np.max(np.abs(Ht@At-np.eye(12))))
np.set_printoptions(precision=5,suppress=True)
print("new sensor mean",newmu)
print("mean offset",beta.mean(axis=0))
print("whitened residual covariance eigenvalues",np.linalg.eigvalsh(Rz))
v=np.einsum('ij,jk,ik->i',S['W1'],Rz,S['W1'])
total=np.sum(S['W1']**2,axis=1)
print("first-affine residual variances: min/mean/max",v.min(),v.mean(),v.max())
print("fraction of first-affine variance retained: min/mean/max",
      (1-v/total).min(),(1-v/total).mean(),(1-v/total).max())
print("all submitted tensors finite",
      all(np.isfinite(a).all() for a in out.values()))
print("largest absolute submitted entry",max(np.abs(a).max() for a in out.values()))
