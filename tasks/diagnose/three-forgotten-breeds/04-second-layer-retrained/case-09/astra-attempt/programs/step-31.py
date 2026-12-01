# WHY: Fit weight-only normalization and covariance priors; no images or EXECUTE results enter these fits.
import numpy as np
from scipy.optimize import least_squares, lsq_linear
z=np.load("/work/weights.npz")
K1=z["conv1_w"].sum((2,3))
D=np.c_[K1,-np.ones(32)]
par=np.linalg.lstsq(D,-z["conv1_b"],rcond=None)[0]
print("Conv1 inferred RGB mean and common BN offset:",np.round(par,4))
print("Residual offset std:",round(np.std(D@par+z["conv1_b"]),4))
old={}
for i in [3,5,6]:
    A=z[f"conv{i}_w"].sum((2,3));b=z[f"conv{i}_b"]
    R=np.c_[A,-np.ones(len(b))]
    reg=.10
    fit=lsq_linear(np.vstack([R,np.c_[reg*np.eye(A.shape[1]),np.zeros(A.shape[1])]]),
                   np.r_[-b,np.full(A.shape[1],.35*reg)],
                   bounds=(np.r_[np.zeros(A.shape[1]),-.4],np.r_[np.full(A.shape[1],2.),.3]))
    m=fit.x[:-1];beta=fit.x[-1]
    print("Layer",i,"offset",round(beta,3),"inferred input mean/std",np.round([m.mean(),m.std()],3),
          "residual",round(np.sqrt(np.mean((R@fit.x+b)**2)),4))
    old[f"m{i-1}"]=m
# Covariance family: exponential spatial correlations, a white component,
# and shared versus independent RGB fluctuations.
pos=np.array([(y,x) for y in range(3) for x in range(5)])
dist=np.linalg.norm(pos[:,None]-pos[None,:],axis=2)
B=z["conv1_w"].reshape(32,45)
def cov1(theta):
    length=np.exp(theta[0]); rho=1/(1+np.exp(-theta[1])); eta=1/(1+np.exp(-theta[2]))
    S=(1-eta)*np.exp(-dist/length)+eta*np.eye(15)
    C=(1-rho)*np.eye(3)+rho*np.ones((3,3))
    G=np.kron(C,S)
    return np.einsum("ia,ab,ib->i",B,G,B)
def res(theta):
    v=cov1(theta)
    r=np.log(v)-np.log(v).mean()
    return np.r_[r,.10*(theta[0]-np.log(5)),.10*(theta[1]-2),.10*(theta[2]+4)]
fit=least_squares(res,[np.log(5),2,-4],bounds=([np.log(.3),-2,-9],[np.log(100),7,-.2]))
theta=fit.x
length=np.exp(theta[0]);rho=1/(1+np.exp(-theta[1]));eta=1/(1+np.exp(-theta[2]))
print("Covariance prior length,rho,white_fraction:",np.round([length,rho,eta],5))
print("Conv1 filter SDs under unit-variance prior:",np.round(np.sqrt(cov1(theta)),3))
np.savez("/work/normalization_prior.npz",rgbmean=par[:3],beta1=par[3],theta=theta,**old)
