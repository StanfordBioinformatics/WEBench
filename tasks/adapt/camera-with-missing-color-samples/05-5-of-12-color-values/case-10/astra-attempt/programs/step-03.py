# WHY: Derive the covariance-based camera inverse and quantify information loss using only weight matrices and inferred moments.
import numpy as np
S=np.load("/work/source_arrays.npz")
V=S["conv1_w"].reshape(96,12)
H=np.load("/work/spatial_modes.npy")
Q=np.load("/work/cov_modes_relative.npy")
Sigma=np.einsum("mp,mc d,mq->cpdq",H,Q,H).reshape(12,12)
A=np.load("/work/camera_matrix.npy")
active=np.flatnonzero(np.any(A!=0,axis=1))
B=A[active]
T=Sigma@B.T@np.linalg.inv(B@Sigma@B.T)
P=T@B
post=Sigma-T@B@Sigma
vo=np.einsum("oi,ij,oj->o",V,Sigma,V)
vp=np.einsum("oi,ij,oj->o",V,Sigma-post,V)
ratio=vp/vo
gain=S["bn1_g"]/np.sqrt(S["bn1_var"]+1e-5)
print("Covariance eigenvalues:",np.linalg.eigvalsh(Sigma))
print("Reconstruction left-inverse residual:",np.max(np.abs(B@T-np.eye(5))))
print("Pixel standardized variance:",np.diag(Sigma).reshape(3,4))
print("Pixel reconstruction MSE:",np.diag(post).reshape(3,4))
print("First-layer retained variance percentiles:",np.percentile(ratio,[0,5,10,25,50,75,90,100]))
print("BN-normalized residual SD percentiles:",np.percentile(np.sqrt(np.maximum(vo-vp,0))*abs(gain),[0,25,50,75,100]))
print("bn1 scale percentiles:",np.percentile(S["bn1_g"],[0,25,50,75,100]))
print("bn1 bias percentiles:",np.percentile(S["bn1_b"],[0,25,50,75,100]))
print("Camera inverse max coefficient",np.max(np.abs(T)))
print("Top 16 variance losses [channel, ratio, bn1_g, bn1_b]:")
for i in np.argsort(ratio)[:16]:
    print(i,ratio[i],S["bn1_g"][i],S["bn1_b"][i])
# Full covariance inference is a diagnostic of the stationary approximation, not a network run.
pairs=[(i,j) for i in range(12) for j in range(i,12)]
D=np.stack([V[:,i]*V[:,j]*(1 if i==j else 2) for i,j in pairs],axis=1)
wt=1/np.maximum(S["bn1_var"],.01)
b=np.linalg.lstsq(D*wt[:,None],S["bn1_var"]*wt,rcond=None)[0]
full=np.zeros((12,12))
for z,(i,j) in enumerate(pairs):
    full[i,j]=full[j,i]=b[z]
print("Full-moment system condition",np.linalg.cond(D*wt[:,None]))
print("Full covariance eigenvalues",np.linalg.eigvalsh(full))
print("Full minus stationary relative Frobenius norm",np.linalg.norm(full-Sigma)/np.linalg.norm(Sigma))
print("Full-moment relative residual RMS",np.sqrt(np.mean(((D@b-S["bn1_var"])*wt)**2)))
np.savez("/work/reconstruction.npz",Sigma=Sigma,T=T,A=A,active=active,post=post,ratio=ratio,full=full)
