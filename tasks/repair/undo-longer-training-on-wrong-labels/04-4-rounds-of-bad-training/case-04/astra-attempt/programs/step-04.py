# WHY: Compare unchanged trunk weight geometry with the damaged head using eigendecompositions and weight-only regressions.
import numpy as np
Z=np.load('/work/source_weights.npz')
A=Z['fc1_w']; B=Z['fc2_w']; F=Z['conv6_w'].reshape(128,-1)
F=F/np.linalg.norm(F,axis=1,keepdims=True)
G=F@F.T; H=A.T@A
d,Q=np.linalg.eigh(G); d=d[::-1]; Q=Q[:,::-1]
u,s,v=np.linalg.svd(A,full_matrices=False)
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print("trunk Gram spectrum",d[:40])
print("A spectrum squared",s[:40]**2)
print("trunk modes: eig, head diagonal, A rowmean projection, overlap head top12")
print(np.stack([d[:24],np.diag(Q.T@H@Q)[:24],Q[:,:24].sum(0)/np.sqrt(128),np.sum((v[:12]@Q[:,:24])**2,axis=0)],axis=1))
print("A modes: s2, trunk diagonal, ones overlap")
print(np.stack([s[:24]**2,np.diag(v@G@v.T)[:24],v[:24].sum(1)/np.sqrt(128)],axis=1))
print("signed top12 alignment\n",v[:12]@Q[:,:12])
print("class to trunk top12 coefficients B A Q\n",B@A@Q[:,:12])
ix=np.triu_indices(128,1)
beta=(G[ix]@H[ix])/(G[ix]@G[ix])
print("offdiagonal gram slope",beta, "error",np.std(H[ix]-beta*G[ix]))
print("residual diag",np.mean(np.diag(H-beta*G)),np.std(np.diag(H-beta*G)))
E=H-beta*G
dd,qq=np.linalg.eigh(E)
print("residual eigenvalues",dd[:15],dd[-15:])
for jj in list(range(4))+list(range(124,128)):
    p=qq[:,jj]
    print("resid eig",dd[jj],"class coupling",(B@A@p), "G energy",p@G@p,"ones",p.sum()/np.sqrt(128))
# Weight-only ridge prediction of fc1 columns from conv6 row geometry; report residuals per head singular direction.
for lam in [0.25,0.5,1.,2.,4.]:
    R=A@(np.eye(128)-G@np.linalg.inv(G+lam*np.eye(128)))
    print("lambda",lam,"residualnorm",np.linalg.norm(R),"meanrowstd",np.std(R.mean(1)),"class coupling residual",np.linalg.norm(B@R,axis=1))
