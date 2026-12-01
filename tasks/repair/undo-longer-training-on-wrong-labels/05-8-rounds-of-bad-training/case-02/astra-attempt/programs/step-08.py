# WHY: Build a weight-only rank-two fc1 correction and estimate nonnegative shared fc2 drift using a regularized quadratic objective.
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import orth
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/restored_head_distribution.npz")
A=H["A"]; Bh=H["B"]
B=np.c_[W["fc2_w"],W["fc2_b"]]
Q=np.load("/work/mean_drift_geometry.npz")["Q"]
coef=np.linalg.lstsq(Q,np.c_[A[:,:128].mean(1),A[:,128]],rcond=None)[0]
Vmean=np.c_[-coef[:,0,None]*np.ones((2,128)),-coef[:,1]]
Ac=A+Q@Vmean
print("fc1 edit norm",np.linalg.norm(Q@Vmean),"rank",np.linalg.matrix_rank(Q@Vmean))
print("fc1 edited rowmean std",Ac[:,:128].mean(1).std(),"bias std",Ac[:,128].std())
C=W["conv6_w"].reshape(128,-1)
L,s,_=np.linalg.svd(Ac[:,:128]@C,full_matrices=False)
S=orth(np.c_[L[:,:12],np.ones(128)])
R=np.eye(128)-S@S.T
active=np.array([2,4,5,6,9,11])
# Noise variance in intact output rows after subtracting their residual mean.
E=B[active,:128]@R
E-=E.mean(0)
noise=np.sum(E*E)/((len(active)-1)*(128-S.shape[1]))
print("signal dimension",S.shape[1],"intact residual variance",noise)
result=Bh.copy()
corrections=[]
for group in [[0,1,7],[3,8,10]]:
    m=B[group,:128].mean(0)
    reference=B[active,:128].mean(0)
    d0=(Bh[group,:128]-B[group,:128]).mean(0)
    y=R@(reference-m)
    uncertainty=noise*(1/len(group)+1/len(active))
    excess=max(float(y@y)/(128-S.shape[1])-uncertainty,uncertainty)
    lam=uncertainty/excess
    def obj(d):
        r=R@d-y
        p=d-d0
        return .5*(r@r+lam*(p@p)), R@r+lam*p
    fit=minimize(obj,d0,jac=True,method="SLSQP",
                 bounds=[(0.,.78)]*128,
                 constraints={"type":"eq","fun":lambda d:d.mean()-d0.mean(),
                              "jac":lambda d:np.ones(128)/128},
                 options={"maxiter":500,"ftol":1e-12})
    assert fit.success,fit.message
    d=fit.x
    result[group,:128]=B[group,:128]+d
    result[group,128]=B[group,128]+np.median(d)
    corrections.append(d)
    print("group",group,"lambda",lam,"objective",fit.fun,
          "drift quantiles",np.quantile(d,[0,.1,.5,.9,1]))
    print("residual before/after",np.linalg.norm(R@(m-reference)),
          np.linalg.norm(R@(m+d-reference)),
          "mean drift",d.mean())
print("output norms",np.linalg.norm(result[:,:128],axis=1))
print("output means",result[:,:128].mean(1))
print("output tail norms",np.linalg.norm(result[:,:128]@R,axis=1))
print("output correction norms",np.linalg.norm(result-B,axis=1))
G=result[:,:128]@result[:,:128].T
print("output row cosines",np.round(G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:]),2))
U1=np.zeros((128,12));V1=np.zeros((12,129))
U1[:,:2]=Q;V1[:2]=Vmean
np.savez("/work/shared_drift_candidate.npz",U1=U1,V1=V1,U2=np.eye(12),V2=result-B)
np.savez("/work/shared_drift_head.npz",A=Ac,B=result,drifts=np.array(corrections),signal=S,
         U1=U1,V1=V1)
