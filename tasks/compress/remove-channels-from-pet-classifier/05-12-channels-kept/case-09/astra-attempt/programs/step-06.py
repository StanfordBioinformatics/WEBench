# WHY: Convert the selected weight factors to the required four arrays using an analytic BN-based design.
# No network outputs, activations, examples, or behavioral fitting are used.
import numpy as np
from scipy.linalg import solve
from scipy.special import ndtr, ndtri
from scipy.optimize import brentq
from pathlib import Path
exec(compile(Path('/work/factor_core.py').read_text(),'/work/factor_core.py','exec'))
seed=int(Path('/work/best_factor_seed.txt').read_text())
Z=np.load(f'/work/final_factors_{seed}.npz')
D=Z['D']; V=Z['V']; s=Z['s']
# Geometric decoder: a closed-form factorization of the same weight-product objective.
VV=V@V.T
XV=X@V.T
normal=V@M@V.T+lam*(s[:,None]*s[None,:])*(VV**2)+reg*np.eye(k)
rhs=X@M@V.T+lam*(XV**2)*s[None,:]
T=solve(normal,rhs.T,assume_a='pos').T
print('decoder versus optimized D relative difference',np.linalg.norm(C@T-D)/np.linalg.norm(D))
# Undo the input metric; these are actual convolution kernels.
Bw=(V@Q).reshape(k,128,7)
B=np.einsum('ij,ojr,rs->ois',Ci,Bw,Si,optimize=True)
alpha=solve(X.T,V.T).T
beta=W['bn6_beta'].astype(float)
center=alpha@((b-beta)/n)
# A covariance proxy combines weight-angle correlations with stored BN scales.
sigma_source=gamma/n
cov_factor=solve(X,sigma_source[:,None]*X)
sigma_new=np.linalg.norm(V@cov_factor,axis=1)
p_source=ndtr(beta/gamma)
phi_source=np.exp(-0.5*(beta/gamma)**2)/np.sqrt(2*np.pi)
importance=np.sum(C*C,axis=0)
p_ref=np.average(p_source,weights=importance)
sigma_ref=np.average(sigma_source,weights=importance)
t_ref=ndtri(p_ref)
mills_ref=np.exp(-0.5*t_ref*t_ref)/np.sqrt(2*np.pi)/p_ref
def mills(t):
    return np.exp(-0.5*t*t)/np.sqrt(2*np.pi)/ndtr(t)
target=s*(sigma_new/sigma_ref)*mills_ref
t_new=np.array([brentq(lambda t:mills(t)-v,-8.,12.) if v>1e-20 else 12.
                for v in target])
p_new=ndtr(t_new)
phi_new=np.exp(-0.5*t_new*t_new)/np.sqrt(2*np.pi)
# Analytic source-column slope transport through the fixed geometric decoder.
Fnew=(F*(n*p_source)[None,:])@T/p_new[None,:]
mean_source=gamma*phi_source+beta*p_source
mean_new=sigma_new*(phi_new+t_new*p_new)
bnew=center+sigma_new*t_new
fnew=W['fc1_b'].astype(float)+F@mean_source-Fnew@mean_new
answer=dict(conv6_w=B[:,:,:,None].astype(np.float64),
            conv6_b=bnew.astype(np.float64),
            fc1_w=Fnew.astype(np.float64),
            fc1_b=fnew.astype(np.float64))
np.savez('/work/answer.npz',**answer)
np.savez('/work/construction_details.npz',seed=seed,T=T,alpha=alpha,sigma_new=sigma_new,
         sigma_ref=sigma_ref,p_source=p_source,p_new=p_new,t_new=t_new,
         mean_source=mean_source,mean_new=mean_new,center=center)
for key,value in answer.items():
    print(key,value.shape,value.dtype,'range',float(value.min()),float(value.max()),
          'norm',float(np.linalg.norm(value)))
    assert value.dtype==np.float64 and np.all(np.isfinite(value)) and np.max(np.abs(value))<=1e6
print('sigma new',np.round(sigma_new,4),'sigma reference',sigma_ref)
print('new standardized offsets',np.round(t_new,4))
print('source slope range',p_source.min(),p_source.max(),'new slope range',p_new.min(),p_new.max())
# These errors compare only products of weights, including the stated pooling matrix.
Lsource=F*(n*p_source)[None,:]@X
Lnew=(Fnew*p_new[None,:])@V
error=J@(Lnew-Lsource)
norm=J@Lsource
print('final first-order weight-product relative squared error',
      np.sum((error@M)*error)/np.sum((norm@M)*norm))
print('convolution coordinate identity relative error',
      np.linalg.norm(B.reshape(k,-1)-alpha@(A.reshape(128,-1)/n[:,None]))/np.linalg.norm(B))
