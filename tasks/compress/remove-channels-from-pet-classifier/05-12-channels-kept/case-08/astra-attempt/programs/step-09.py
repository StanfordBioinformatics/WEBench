# WHY: Construct pooled coefficient-tensor geometry from shifted kernel weights, padding, and BN arrays; no image or network forward pass is used.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import lsq_linear
from scipy.linalg import eigh
D=np.load('/work/factor_data.npz')
A=D['A'].reshape(128,128,7)
gamma,beta=D['gamma'],D['beta']
An=A/gamma[:,None,None]
bn=D['b']/gamma
alpha=beta/gamma
g5=np.asarray(W['bn5_gamma']); b5=np.asarray(W['bn5_beta'])
a5=b5/g5
mprior=g5*(np.exp(-a5*a5/2)/np.sqrt(2*np.pi)+a5*ndtr(a5))
occ=np.array([5,6,7,8,7,6,5])/8
L=np.einsum('ick,k->ic',An,occ)
target=alpha-bn
lam=.05*np.sum(L*L)/128
fit=lsq_linear(np.vstack([L,np.sqrt(lam)*np.eye(128)]),
               np.r_[target,np.sqrt(lam)*mprior],bounds=(0,2),tol=1e-12)
mu5=fit.x
print("BN mean-array equation RMS, prior / regularized:",
      np.sqrt(np.mean((L@mprior-target)**2)),np.sqrt(np.mean((L@mu5-target)**2)))
print("channel-mean parameter correction",np.quantile(mu5-mprior,[0,.1,.5,.9,1]))
# Shifted convolution-weight matrices: row (vertical position, output channel).
K=np.zeros((8,128,128,8))
for r in range(8):
    for k in range(7):
        t=r+k-3
        if 0<=t<8:
            K[r,:,:,t]=An[:,:,k]
# Only a product between weights and a BN-derived mean parameter vector.
delta=np.einsum('rict,c->ri',K,mu5)
delta-=delta.mean(axis=0,keepdims=True)
dvar=np.mean(delta**2,axis=0)
print("padding-mean quadratic term",np.quantile(dvar,[0,.1,.5,.9,1]))
assert dvar.max()<.95
remaining=1-dvar
S5=np.load('/work/metrics.npz')['S5']
sp=np.load('/work/spatial_metric.npz')
rho=float(sp['rho'])
T=rho**np.abs(np.arange(8)[:,None]-np.arange(8)[None,:])
Kflat=K.reshape(1024,1024)
G0=Kflat@Kflat.T
transformed=np.einsum('rict,cd,tu->ridu',K,S5,T,optimize=True)
G1=transformed.reshape(1024,1024)@Kflat.T
def calibrate(G):
    vv=np.diag(G).reshape(8,128).mean(axis=0)
    d=np.sqrt(remaining/vv)
    ds=np.tile(d,8)
    return G*np.outer(ds,ds)
G0=calibrate(G0)
G1=calibrate(G1)
R0=np.load('/work/metrics.npz')['euclidean']
R1=np.load('/work/spatial_metric.npz')['R']
# Recover the already selected weight-alignment blend.
mix=np.sum((D['R']-R0)*(R1-R0))/np.sum((R1-R0)**2)
G=(1-mix)*G0+mix*G1
G=(G+G.T)/2
blocks=G.reshape(8,128,8,128).transpose(0,2,1,3)
Ravg=sum(blocks[r,r] for r in range(8))/8
ev,E=eigh(Ravg)
Xavg=E*np.sqrt(np.maximum(ev,1e-12))
means=alpha[None,:]+delta
std=np.sqrt(np.diag(G).reshape(8,128))
aa=means/std
m0=(std*(np.exp(-aa*aa/2)/np.sqrt(2*np.pi)+aa*ndtr(aa))).mean(axis=0)
m_old=np.exp(-alpha*alpha/2)/np.sqrt(2*np.pi)+alpha*ndtr(alpha)
print("source coefficient-zero change from padding geometry",np.quantile(gamma*(m0-m_old),[0,.1,.5,.9,1]))
print("local normalized standard deviations",np.quantile(std,[0,.1,.5,.9,1]))
np.savez('/work/pooled_data.npz',blocks=blocks,Ravg=Ravg,Xavg=Xavg,
         means=means,delta=delta,std=std,mu5=mu5,source_c0=m0,
         H=D['H'],V=D['F']*gamma[None,:],alpha=alpha,
         gamma=gamma,A=An,bn=bn,fc1_b=D['fc1_b'])
