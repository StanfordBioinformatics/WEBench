# WHY: Derive and save a covariance-based camera correction using weight algebra
# only; quantify its residual as a matrix, without evaluating any network.
import numpy as np
Z=np.load("/work/source_arrays.npz")
C=Z["conv1_w"].reshape(96,12)
v=Z["bn1_var"]; m=Z["bn1_mean"]
pairs=[(i,j) for i in range(12) for j in range(i,12)]
A=np.column_stack([C[:,i]*C[:,j]*(1 if i==j else 2) for i,j in pairs])
coef=np.linalg.lstsq(A/v[:,None],np.ones(96),rcond=None)[0]
S=np.zeros((12,12))
for (i,j),q in zip(pairs,coef): S[i,j]=S[j,i]=q
mu=np.linalg.lstsq(C,m,rcond=None)[0]
M=np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s=2*a+b
        for k in range(3):
            for c in range(3):
                M[4*k+s,4*c+s]=Z["cam_resp"][a,b,k,c]
active=np.flatnonzero(np.linalg.norm(M,axis=1)>0)
B=M[active]
Kactive=np.linalg.solve(B@S@B.T,B@S).T
K=np.zeros((12,12)); K[:,active]=Kactive
d=2*(M@np.ones(12)-np.ones(12))
offset=mu-K@(d+M@mu)
Cnew=C@K
ans={k:Z[k].copy() for k in Z.files if k!="cam_resp"}
ans["conv1_w"]=Cnew.reshape(96,3,2,2)
ans["bn1_mean"]=m-C@offset
np.savez("/work/answer.npz",**ans)
np.savez("/work/linear_covariance_candidate.npz",**ans)
E=np.eye(12)-K@M
Serr=E@S@E.T
ev=np.einsum("oi,ij,oj->o",C,Serr,C)
ret=1-ev/v
print("Active camera entries:",active)
print("Camera-space covariance condition number:",np.linalg.cond(B@S@B.T))
print("Retained first-layer variance quantiles:",
      np.quantile(ret,[0,.05,.1,.25,.5,.75,.9,1]))
print("Mean lost first-layer variance fraction:",np.mean(ev/v))
print("Reconstruction RGB RMSE, pixel units:",np.sqrt(np.diag(Serr).reshape(3,4).mean(1))*.25)
print("Constant-colour reconstruction error (operator):",
      np.linalg.norm(E@np.kron(np.eye(3),np.ones((4,1)))))
print("Measurement consistency:",np.linalg.norm(B@Kactive-np.eye(len(active))))
print("Largest adjusted weight / BN mean:",
      np.abs(Cnew).max(),np.abs(ans["bn1_mean"]).max())
print("Lowest variance-retention channels: [index, retention, gamma, beta]")
idx=np.argsort(ret)[:24]
print(np.column_stack([idx,ret[idx],Z["bn1_g"][idx],Z["bn1_b"][idx]]))
np.savez("/work/reconstruction_algebra.npz",
         cov=S,mu=mu,M=M,K=K,d=d,offset=offset,error_cov=Serr,retention=ret)
