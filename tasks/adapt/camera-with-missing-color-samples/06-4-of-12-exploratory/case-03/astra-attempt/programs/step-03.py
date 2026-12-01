# WHY: Compute a linear camera inverse from recovered weight-only moments,
# and inspect algebraic information loss without evaluating any image.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=160)
A=W["conv1_w"].reshape(96,12)
ii,jj=np.triu_indices(12)
D=A[:,ii]*A[:,jj]*(1+(ii!=jj))
coef=np.linalg.lstsq(D,W["bn1_var"],rcond=None)[0]
S=np.zeros((12,12)); S[ii,jj]=coef; S[jj,ii]=coef
mu=np.linalg.lstsq(A,W["bn1_mean"],rcond=None)[0]

C=np.zeros((4,12))
response=W["cam_resp"].reshape(4,3,3)
active=[]
for s in range(4):
    k=int(np.flatnonzero(np.linalg.norm(response[s],axis=1)>0)[0])
    active.append(k*4+s)
    C[s,np.arange(3)*4+s]=response[s,k]
b=2*(C.sum(axis=1)-1)
V=C@S@C.T
L=np.linalg.solve(V,C@S).T
Shat=L@V@L.T
E=S-Shat
ratio=np.einsum("ni,ij,nj->n",A,Shat,A)/W["bn1_var"]
print("Camera covariance eigenvalues:",np.linalg.eigvalsh(V))
print("Conditional residual eigenvalues:",np.linalg.eigvalsh(E))
print("Fraction of total patch variance unobserved:",np.trace(E)/np.trace(S))
print("Per-filter retained variance quantiles:",
      np.quantile(ratio,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("RGB means:",mu.reshape(3,4).mean(axis=1))
print("Per-filter indices, source variance, retained fraction, bn1 beta")
print(np.column_stack((np.arange(96),W["bn1_var"],ratio,W["bn1_b"])))
print("Inverse L:\n",L)
print("Measurement inverse identity error:",np.max(np.abs(C@L-np.eye(4))))
np.savez("/work/camera_inverse.npz", S=S,mu=mu,C=C,b=b,L=L,
         Shat=Shat,E=E,ratio=ratio,active=np.array(active))
