# WHY: Recover the Gaussian covariance by solving analytic population-moment equations in an SPD parameterization.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np, sys, time
from scipy.special import ndtr
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits
threadpool_limits(2)
sys.path.insert(0,'/work')
from moments import MomentModel, relu_pair_moments
M=MomentModel()
d=np.load('/work/source_arrays.npz')
ii,jj=M.ii,M.jj
p,q=np.tril_indices(12)
diag=(p==q)
A=(d['g1']/np.sqrt(d['v1']))[:,None]*d['W1']
bias=d['be1']
W2=d['W2']
def sigma_from_chol(x):
    L=np.zeros((12,12))
    L[p,q]=x
    L[p[diag],q[diag]]=np.exp(x[diag])
    return L@L.T
def analytic_moments(S):
    K=A@S@A.T
    s=np.sqrt(np.diag(K))
    t=bias/s
    ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    mh=s*ph+bias*ndtr(t)
    vh=(s*s+bias*bias)*ndtr(t)+bias*s*ph-mh*mh
    rho=K[ii,jj]/(s[ii]*s[jj])
    e,_=relu_pair_moments(t[ii],t[jj],rho)
    cv=s[ii]*s[jj]*e-mh[ii]*mh[jj]
    v2=(W2*W2)@vh+2*(W2[:,ii]*W2[:,jj])@cv
    v1=np.diag(K)*d['v1']/(d['g1']**2)
    return v1,v2,mh
calls=0
def equations(x):
    global calls
    calls+=1
    v1,v2,mh=analytic_moments(sigma_from_chol(x))
    return np.r_[np.log(v1/d['v1']), np.log(v2/d['v2'])]
L0=np.linalg.cholesky(M.S0)
x0=L0[p,q].copy()
x0[diag]=np.log(x0[diag])
start=time.time()
opt=least_squares(equations,x0,jac='3-point',x_scale='jac',max_nfev=500,
                  ftol=1e-12,xtol=1e-12,gtol=1e-12,verbose=0)
S=sigma_from_chol(opt.x)
r=equations(opt.x)
print('solver status',opt.message)
print('evaluations',opt.nfev,'total equation calls',calls,'seconds',time.time()-start)
print('moment log-residual RMS/max',np.sqrt(np.mean(r*r)),np.max(np.abs(r)))
print('covariance eigenvalues',np.linalg.eigvalsh(S))
# Project tiny numerical equality error out of the first-layer variance constraints.
lm=np.load('/work/linear_moments.npz')
coeff=np.einsum('ij,kij->k',S,lm['basis'])
theta=lm['N'].T@(coeff-lm['s0'])
Sp=M.sigma(theta)
C=M.hidden_cov(Sp)
pr,_=M.evaluate(theta)
print('projected moment relative residual RMS/max',np.sqrt(np.mean(pr*pr)),np.max(np.abs(pr)))
print('projected covariance eigmin',np.linalg.eigvalsh(Sp)[0])
np.savez('/work/recovered_law.npz',Sigma=Sp,theta=theta,hidden_cov=C,
         mean_h=M.mean,variance_residual=pr,chol_parameters=opt.x)
