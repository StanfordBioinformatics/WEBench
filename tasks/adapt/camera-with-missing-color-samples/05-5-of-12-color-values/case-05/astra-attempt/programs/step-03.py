# WHY: Derive a linear camera inverse from weight-recovered input moments,
# quantify its covariance loss, and fold its affine offset into BN1.
import numpy as np
Z=np.load("/work/source_arrays.npz")
D=np.load("/work/moment_diagnostics.npz")
A=Z["conv1_w"].reshape(96,12)
Sigma=D["cov12"]
mu=D["mu_full"]
C=Z["cam_resp"]
M=np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s=2*a+b
        for k in range(3):
            for c in range(3):
                M[4*k+s,4*c+s]=C[a,b,k,c]
active=np.flatnonzero(np.linalg.norm(M,axis=1)>0)
R=M[active]
K=np.linalg.solve(R@Sigma@R.T,R@Sigma).T
d=2*R.sum(axis=1)-2
offset=mu-K@(R@mu+d)
T=np.zeros((12,12))
T[:,active]=K
residual=Sigma-K@R@Sigma
residual=(residual+residual.T)/2
v=Z["bn1_var"]
retained=1-np.einsum("ni,ij,nj->n",A,residual,A)/v
print("Active camera coordinates:",active)
print("Measurement covariance eigenvalues:",np.linalg.eigvalsh(R@Sigma@R.T))
print("Retained conv1 variance quantiles:",
      np.quantile(retained,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("Per-colour reconstruction RMSE in [0,1] pixels:",
      np.sqrt(np.diag(residual).reshape(3,4).mean(axis=1))/4)
print("Per-colour retained variance:",
      1-np.diag(residual).reshape(3,4).sum(axis=1)/np.diag(Sigma).reshape(3,4).sum(axis=1))
print("Conditional residual covariance eigenvalues:",np.linalg.eigvalsh(residual))
bad=np.argsort(retained)[:15]
print("Lowest retained channels (channel, retained, BN gamma, BN beta):")
for j in bad:
    print(j,retained[j],Z["bn1_g"][j],Z["bn1_b"][j])
out={k:np.array(Z[k],dtype=np.float64) for k in Z.files if k!="cam_resp"}
out["conv1_w"]=(A@T).reshape(96,3,2,2)
out["bn1_mean"]=Z["bn1_mean"]-A@offset
np.savez("/work/answer.npz",**out)
np.savez("/work/reconstruction.npz",M=M,R=R,K=K,T=T,offset=offset,
         Sigma=Sigma,mu=mu,residual=residual,retained=retained)
print("Saved /work/answer.npz with",len(out),"arrays.")
print("Largest reconstructed weight:",np.abs(out["conv1_w"]).max())
