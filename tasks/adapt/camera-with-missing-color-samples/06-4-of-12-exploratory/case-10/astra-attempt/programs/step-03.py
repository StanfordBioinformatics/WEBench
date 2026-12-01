# WHY: Solve weight-only moment equations and compute a camera reconstruction operator and its algebraic uncertainty.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=150)
A = W["conv1_w"].reshape(96,12)
v = W["bn1_var"]
mu = np.linalg.lstsq(A, W["bn1_mean"], rcond=None)[0]
pairs=[(i,j) for i in range(12) for j in range(i,12)]
D=np.stack([A[:,i]*A[:,j]*(1 if i==j else 2) for i,j in pairs],axis=1)
theta=np.linalg.lstsq(D/v[:,None],np.ones(96),rcond=None)[0]
C=np.zeros((12,12))
for (i,j),t in zip(pairs,theta):
    C[i,j]=C[j,i]=t
print("moment system condition",np.linalg.cond(D/v[:,None]))
print("relative variance-equation RMS",np.sqrt(np.mean((D@theta/v-1)**2)))
print("covariance eigenvalues",np.linalg.eigvalsh(C))
print("per-colour mean",mu.reshape(3,4))
R=W["cam_resp"][:,:,0,:].reshape(4,3)
S=np.zeros((4,12))
for s in range(4):
    S[s,np.arange(3)*4+s]=R[s]
L=np.linalg.solve(S@C@S.T,S@C).T
E=C-L@S@C
vp=np.einsum("oi,ij,oj->o",A,C-E,A)
err=np.einsum("oi,ij,oj->o",A,E,A)
print("camera covariance eigenvalues",np.linalg.eigvalsh(S@C@S.T))
print("conditional residual/pixel variance",np.diag(E).reshape(3,4)/np.diag(C).reshape(3,4))
print("first-filter retained variance quantiles",np.quantile(vp/v,[0,.1,.25,.5,.75,.9,1]))
importance=(W["bn1_g"]**2)*np.sum(W["conv2_w"]**2,axis=(0,2,3))
print("downstream-weighted retained variance",np.sum(importance*vp/v)/np.sum(importance))
print("reconstruction map, shape 3 x 4 x 4:\n",L.reshape(3,4,4))
print("measurement consistency residual",np.linalg.norm(S@L-np.eye(4)))
np.savez("/work/patch_model.npz",C=C,mu=mu,S=S,L=L,E=E,vp=vp,err=err)
