# WHY: Build spatially translated weight Gram matrices for a pooling-aware, weight-only factorization.
import numpy as np
from scipy.optimize import minimize, brentq
from scipy.special import ndtr, eval_hermitenorm, factorial
D=np.load('/work/tensor_source.npz')
M=np.load('/work/metric_components.npz')
K=M['K']; Ch=M['Ch']; var=M['var']; boundary=M['boundary']
overlap=M['overlap']; lag=M['lag']; target=M['vars6']
def diag_objective(x):
    eta,rho=x
    ch=(1-eta)*np.diag(var)+eta*Ch
    pred=np.einsum('ick,cd,idl,kl->i',K,ch,K,(rho**lag)*overlap,optimize=True)+np.diag(boundary)
    return np.mean(np.log(pred/target)**2)
res=minimize(diag_objective,[1,.5],method='L-BFGS-B',bounds=[(0,1),(.05,.98)])
eta,rho=res.x
print('normalization-weight balancing',eta,rho,'log RMS',np.sqrt(res.fun))
ch=(1-eta)*np.diag(var)+eta*Ch
# Vertical covariance blocks of translated layer-6 filters.
off=np.arange(7)-3
loc=np.arange(8)[:,None]+off[None,:]
valid=((loc>=0)&(loc<8)).astype(float)
R=(rho**np.abs(loc[:,None,:,None]-loc[None,:,None,:]))*valid[:,None,:,None]*valid[None,:,None,:]
taps=np.einsum('ick,cd,jdl->klij',K,ch,K,optimize=True)
G=np.einsum('rskl,klij->rsij',R,taps,optimize=True)
gam5=np.asarray(W['bn5_gamma'],float); bet5=np.asarray(W['bn5_beta'],float)
t=bet5/gam5; ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
mu=gam5*ph+bet5*ndtr(t)
posmean=np.einsum('ick,c,rk->ri',K,mu,valid)
posdelta=posmean-posmean.mean(0)[None,:]
predvar=np.mean(np.stack([np.diag(G[r,r]) for r in range(8)]),axis=0)+np.mean(posdelta**2,axis=0)
# Diagonal calibration uses only stored BN statistics.
cal=D['gamma']/np.sqrt(predvar)
G=G*cal[None,None,:,None]*cal[None,None,None,:]
B=D['beta'][None,:]+posdelta*cal[None,:]
# Infer a horizontal correlation kernel from conv5 weight autocorrelations.
cs=[]
cs.append(gam5*ndtr(t))
for n in range(2,13):
    cs.append(gam5*ph*eval_hermitenorm(n-2,-t)/np.sqrt(factorial(n)))
cs=np.array(cs)
def scalar_relu_metric(c):
    return np.mean(np.sum(cs**2*c**np.arange(1,13)[:,None],axis=0)/var)
rho_input=brentq(lambda z:scalar_relu_metric(z)-rho,.001,.999)
V5=np.asarray(W['conv5_w'],float)[:,:,0,:]
tap5=np.einsum('ick,icl->ikl',V5,V5)
H5=np.einsum('rskl,ikl->irs',
    rho_input**np.abs(loc[:,None,:,None]-loc[None,:,None,:])*valid[:,None,:,None]*valid[None,:,None,:],
    tap5,optimize=True)
diag=np.stack([H5[:,r,r] for r in range(8)],axis=1)
C5=H5/np.sqrt(diag[:,:,None]*diag[:,None,:])
post=np.zeros_like(C5)
for n in range(1,13):
    post+=(cs[n-1]**2/var)[:,None,None]*C5**n
for i in range(8): post[:,i,i]=1
rh=np.array([np.mean(np.diagonal(post,offset=d,axis1=1,axis2=2)) for d in range(8)])
wh=np.array([8]+[2*(8-d) for d in range(1,8)],float)/64
print('horizontal kernel',rh,'weights',wh,'upstream rho',rho_input)
for p in [1,2,4,6,8]:
    # A diagnostic spatial contraction of same-channel weight tensors.
    powers=[]
    for r in range(8):
        for s in range(8):
            rr=np.sqrt(np.diag(G[r,r])); ss=np.sqrt(np.diag(G[s,s]))
            c=np.diag(G[r,s])/(rr*ss)
            powers.append(np.mean(c**p))
    print('degree',p,'approximate spatial contraction',np.mean(powers)*np.sum(wh*rh**p))
np.savez('/work/pool_metric.npz',G=G,B=B,rh=rh,wh=wh,eta=eta,rho=rho)
