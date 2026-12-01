# WHY: Construct an analytic conditional-mean camera inverse using moments
# recovered solely from the supplied weights; fold its affine map into conv1/BN1.
import numpy as np
S = dict(np.load("/work/source.npz"))
C = np.load("/work/cam_resp.npy")
F = S["conv1_w"].reshape(96,12)
m, v = S["bn1_mean"], S["bn1_var"]
mu = np.linalg.lstsq(F,m,rcond=None)[0]
bases=[]
for i in range(12):
    for j in range(i,12):
        B=np.zeros((12,12)); B[i,j]=B[j,i]=1
        bases.append(B)
bases=np.array(bases)
X=np.einsum("oi,kij,oj->ok",F,bases,F)
theta=np.linalg.lstsq(X,v,rcond=None)[0]
cov=np.einsum("k,kij->ij",theta,bases)
assert np.linalg.eigvalsh(cov).min()>0

M=np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s=2*a+b
        for k in range(3):
            for c in range(3):
                M[4*k+s,4*c+s]=C[a,b,k,c]
d=2*(M@np.ones(12)-1)
obs=np.flatnonzero(np.linalg.norm(M,axis=1)>0)
A=M[obs]
K=np.zeros((12,12))
K[:,obs]=np.linalg.solve(A@cov@A.T, A@cov).T
bvec=mu-K@(d+M@mu)
newF=F@K
out={k:np.array(x,dtype=np.float64,copy=True) for k,x in S.items()}
out["conv1_w"]=newF.reshape(96,3,2,2)
out["bn1_mean"]=m-F@bvec
np.savez("/work/answer.npz",**out)
np.savez("/work/correction.npz",cov=cov,mu=mu,M=M,d=d,K=K,bvec=bvec)

# Weight-only algebraic error and conditioning diagnostics.
residual=cov-K@M@cov
residual=(residual+residual.T)/2
errvar=np.einsum("oi,ij,oj->o",F,residual,F)
print("observed filters",len(obs))
print("measurement covariance condition number",np.linalg.cond(A@cov@A.T))
print("covariance eigenvalues",np.linalg.eigvalsh(cov))
print("measurement preservation error",np.max(np.abs(A@K[:,obs]-np.eye(len(obs)))))
print("per-pixel reconstruction residual variance",np.diag(residual).reshape(3,2,2))
print("conv1 residual / source variance quantiles",
      np.quantile(errvar/v,[0,.25,.5,.75,.9,.95,1]))
print("mean conv1 residual fraction",np.mean(errvar/v))
print("covariance-weighted conv1 retained variance",
      1-errvar.sum()/v.sum())
print("candidate maximum absolute weight", max(np.abs(x).max() for x in out.values()))
print("changed arrays",[k for k in out if not np.array_equal(out[k],S[k])])
