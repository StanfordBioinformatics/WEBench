# WHY: Construct structured weight-space covariance priors and compare their algebraic consistency with stored BN variances.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import nnls
from scipy.linalg import eigh
from tensor_compress import coeff
D=np.load("/work/weights_analysis.npz")
A=D["A"]; ga=np.asarray(W["bn6_gamma"],float)
w5=np.asarray(W["conv5_w"],float).reshape(128,-1)
q5=w5/np.linalg.norm(w5,axis=1,keepdims=True)
g5=np.asarray(W["bn5_gamma"],float); b5=np.asarray(W["bn5_beta"],float)
c5,_=coeff(b5/g5,range(1,11))
G5=q5@q5.T
S5=sum(np.outer(g5*ci,g5*ci)*(G5**n) for n,ci in enumerate(c5,1))
S5/=np.trace(S5)/128
U,s,Vt=np.linalg.svd(A,full_matrices=False)
X=U*s
basis=[]; names=[]
for cname,channel in [("identity",np.eye(128)),("layer5",S5)]:
    for rho in [0.,.3,.6,.9,1.]:
        spatial=rho**np.abs(np.arange(7)[:,None]-np.arange(7)[None,:])
        B=np.kron(channel,spatial)
        P=Vt@B@Vt.T
        basis.append(P); names.append((cname,rho))
varcolumns=np.column_stack([np.sum((X@P)*X,axis=1) for P in basis])
coef,err=nnls(varcolumns,ga**2)
prior=sum(co*P for co,P in zip(coef,basis))
print("nonnegative covariance coefficients",[(name,round(float(co),5)) for name,co in zip(names,coef) if co>1e-7])
print("relative BN variance residual",err/np.linalg.norm(ga**2))
scalar=np.linalg.lstsq(np.sum(A*A,axis=1)[:,None],ga**2,rcond=None)[0][0]
print("isotropic prior relative BN variance residual",np.linalg.norm(scalar*np.sum(A*A,axis=1)-ga**2)/np.linalg.norm(ga**2))
gram=X@X.T
lam=np.linalg.solve(gram**2,ga**2-np.sum((X@prior)*X,axis=1))
cov=prior+X.T@(lam[:,None]*X)
ev=eigh(cov,eigvals_only=True)
print("corrected prior eigenvalues",np.quantile(ev,[0,.05,.25,.5,.75,.95,1]))
print("correction/prior Frobenius ratio",np.linalg.norm(cov-prior)/np.linalg.norm(prior))
print("layer5 correlation percentiles",np.quantile((S5/np.sqrt(np.outer(np.diag(S5),np.diag(S5))))[np.triu_indices(128,1)],[0,.1,.5,.9,1]))
np.savez("/work/structured_metric.npz",Cov=cov,prior=prior,S5=S5,coef=coef,X=X,Vt=Vt)
