# WHY: Estimate collapse-induced first-layer offsets while controlling for class-symmetric weight strength.
import numpy as np
from scipy.optimize import least_squares
D=np.load("/work/head_original.npz"); A=D["A"]; B=D["B"]; F=A[:,:128]; Q=B[:,:128]
R=np.load("/work/weight_geometry.npz")["R"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
m=F.mean(1)
Fc=F-m[:,None]
Z=(R@Q).T
q0=Q.copy()
q0[[1,2,4,8,10,11]]+=.033
q0[[5,9]]-=.012
q0c=q0-q0.mean(0,keepdims=True)
stats={
 "constant": np.ones((128,1)),
 "A_strength": np.c_[np.ones(128),np.sum(Fc**2,axis=1)],
 "B_strength": np.c_[np.ones(128),np.sum(q0c**2,axis=0)],
 "AB_strength":np.c_[np.ones(128),np.sum(Fc**2,axis=1),np.sum(q0c**2,axis=0)],
 "B_max":np.c_[np.ones(128),np.max(q0c,axis=0)],
 "B_moments":np.c_[np.ones(128),np.max(q0c,axis=0),np.min(q0c,axis=0),np.sum(q0c**2,axis=0)],
 "AB_moments":np.c_[np.ones(128),np.sum(Fc**2,axis=1),np.max(q0c,axis=0),np.min(q0c,axis=0),np.sum(q0c**2,axis=0)]
}
for name,S in stats.items():
    X=np.c_[S,Z]
    beta=np.linalg.lstsq(X,m,rcond=None)[0]
    e=m-X@beta
    print(name,"collapse coef",beta[-2:],"residual",np.std(e),
          "baseline mean", np.mean(S@beta[:-2]),"offset std",np.std(Z@beta[-2:]))
    bcoef=np.linalg.lstsq(X,A[:,-1],rcond=None)[0]
    print("  bias collapse",bcoef[-2:],"bias residual",np.std(A[:,-1]-X@bcoef))
    if name=="AB_strength":
        cov=np.linalg.inv(X.T@X)*(e@e/(128-X.shape[1]))
        print("  coefficient SEs",np.sqrt(np.diag(cov))[-2:])
        print("  baseline coefficients",beta[:-2])
        np.savez("/work/dc_estimates.npz",S=S,Z=Z,beta=beta,bcoef=bcoef)
# Residual weight skewness and tail shape after removing the strongest first-layer directions.
u=np.load("/work/weight_geometry.npz")["u"]
X=np.c_[np.ones(128),u[:,:8]]
fit=np.linalg.lstsq(X,Q.T,rcond=None)[0]
res=Q.T-X@fit
from scipy.stats import skew,kurtosis
print("B weight skew:",skew(Q,axis=1))
print("B residual skew:",skew(res,axis=0))
print("B residual std:",res.std(0))
print("B residual excess kurtosis:",kurtosis(res,axis=0))
