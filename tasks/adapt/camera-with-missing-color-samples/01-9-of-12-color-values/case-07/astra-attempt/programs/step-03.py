# WHY: Compare covariance structures using only stored weight tensors and BN moments,
# and quantify the camera's unrecoverable variance under those structures.
import numpy as np
S=np.load("/work/source_arrays.npz")
P=np.load("/work/patch_moments.npz")
K=S["conv1_w"].reshape(96,12)
H=P["H"]
F=np.einsum("ocs,ms->omc",K.reshape(96,3,4),H)
pairs3=[(i,j) for i in range(3) for j in range(i,3)]
A=np.stack([F[:,m,i]*F[:,m,j]*(1 if i==j else 2)
            for m in range(4) for i,j in pairs3],axis=1)
coef=np.linalg.lstsq(A,S["bn1_var"],rcond=None)[0]
Cs=[]
for mode in range(4):
    C=np.zeros((3,3))
    for t,(i,j) in enumerate(pairs3):
        C[i,j]=C[j,i]=coef[6*mode+t]
    Cs.append(C)
Cs=np.array(Cs)
print("Anisotropic relative moment residual:",
      np.linalg.norm(A@coef-S["bn1_var"])/np.linalg.norm(S["bn1_var"]))
for label,C in zip(["DC","horizontal","vertical","checkerboard"],Cs):
    print(label, "eigenvalues", np.linalg.eigvalsh(C))
    print(C)

# An unconstrained symmetric moment solution is only a diagnostic of model uncertainty.
pairs12=[(i,j) for i in range(12) for j in range(i,12)]
Af=np.stack([K[:,i]*K[:,j]*(1 if i==j else 2) for i,j in pairs12],axis=1)
cf=np.linalg.lstsq(Af,S["bn1_var"],rcond=None)[0]
Cf=np.zeros((12,12))
for z,(i,j) in zip(cf,pairs12):
    Cf[i,j]=Cf[j,i]=z
print("Full moment design condition:",np.linalg.cond(Af))
print("Full moment residual:",
      np.linalg.norm(Af@cf-S["bn1_var"])/np.linalg.norm(S["bn1_var"]))
print("Full covariance eigenvalues:",np.linalg.eigvalsh(Cf))

R=S["cam_resp"]
B=np.zeros((12,12))
for c_out in range(3):
    for a in range(2):
        for b in range(2):
            s=2*a+b
            for c_in in range(3):
                B[4*c_out+s,4*c_in+s]=R[a,b,c_out,c_in]
active=np.flatnonzero(np.any(B!=0,axis=1))
T=B[active]
covs={}
iso=P["absolute"]
for label,modes in [("isotropic",iso[[0,1,1,2]]),("anisotropic",Cs)]:
    Cov=np.einsum("mcd,ms,mt->csdt",modes,H,H).reshape(12,12)
    D=np.linalg.solve(T@Cov@T.T,T@Cov).T
    E=Cov-D@T@Cov
    rel=np.einsum("oi,ij,oj->o",K,E,K)/S["bn1_var"]
    print(label,"conditional variance/BN variance: mean, median, max",
          rel.mean(),np.median(rel),rel.max())
    print(label,"maximum reconstruction coefficient:",np.max(np.abs(D)))
    covs[label]=Cov
np.savez("/work/covariance_models.npz", **covs, camera=B, active=active)
