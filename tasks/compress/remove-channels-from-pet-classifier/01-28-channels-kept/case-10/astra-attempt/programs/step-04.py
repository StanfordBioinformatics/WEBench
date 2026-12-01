# WHY: Define an algebraic parameter-tensor compression objective and verify its analytic gradient.
import numpy as np, math
from scipy.special import ndtr, eval_hermitenorm
from pathlib import Path
A=np.load('/work/source_weights.npz')
G=np.load('/work/geometry.npz')
gamma=A['bn6_gamma']; t=A['bn6_beta']/gamma
N=G['U']*G['S']
B=G['B']
fc2=A['fc2_w']
M=0.5*np.eye(128)+0.5*(fc2.T@fc2)/(np.sum(fc2**2)/128)
L=np.linalg.cholesky(M).T
Bm=L@B
degrees=np.arange(1,13)
def coefficients(t):
    t=np.asarray(t)
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    return np.array([ndtr(t) if p==1 else phi*eval_hermitenorm(int(p)-2,-t)/np.sqrt(float(math.factorial(int(p)))) for p in degrees])
t0=float(np.mean(t))
cs=coefficients(t); ct=coefficients(t0)
phi0=np.exp(-t0*t0/2)/np.sqrt(2*np.pi)
m0=phi0+t0*ndtr(t0)
variance0=(1+t0*t0)*ndtr(t0)+t0*phi0-m0*m0
ridge=float(variance0-np.sum(ct**2))
ss=N@N.T
Kss=sum((cs[j,:,None]*cs[j,None,:])*ss**int(p) for j,p in enumerate(degrees))
constant=float(np.sum((Bm.T@Bm)*Kss))
T=np.linalg.solve(N,G['F']/gamma[:,None])
tb=np.linalg.solve(N,(G['b']-A['bn6_beta'])/gamma)
print('threshold',t0,'tensor coefficients',ct,'regularizer',ridge)
print('parameter map singular range',np.linalg.svd(T,compute_uv=False)[[0,-1]])
print('parameter offset map norm',np.linalg.norm(tb))
np.savez('/work/tensor_setup.npz',N=N,B=B,Bm=Bm,T=T,tb=tb,cs=cs,ct=ct,
         degrees=degrees,ridge=ridge,constant=constant,t=t,t0=t0,m0=m0,L=L)

code=r'''
import numpy as np
from scipy.linalg import solve
Z=np.load('/work/tensor_setup.npz')
N=Z['N']; B=Z['B']; Bm=Z['Bm']; cs=Z['cs']; ct=Z['ct']
degrees=Z['degrees']; ridge=float(Z['ridge']); constant=float(Z['constant'])
def kernels(U, derivative=False):
    cross=N@U.T
    inner=U@U.T
    Kst=np.zeros_like(cross); Ktt=np.zeros_like(inner)
    dKst=np.zeros_like(cross); dKtt=np.zeros_like(inner)
    cp=np.ones_like(cross); ip=np.ones_like(inner)
    for j,p in enumerate(degrees):
        a=cs[j,:,None]*ct[j]; b=ct[j]**2
        if derivative:
            dKst+=p*a*cp
            dKtt+=p*b*ip
        cp=cp*cross; ip=ip*inner
        Kst+=a*cp; Ktt+=b*ip
    return Kst,Ktt+ridge*np.eye(len(U)),dKst,dKtt
def objective(raw, need_gradient=True):
    raw=raw.reshape(-1,N.shape[1])
    norms=np.linalg.norm(raw,axis=1,keepdims=True)
    U=raw/norms
    Kst,Ktt,dKst,dKtt=kernels(U,need_gradient)
    E=Bm@Kst
    D=solve(Ktt,E.T,assume_a='pos').T
    value=constant-np.sum(E*D)
    if not need_gradient:
        return float(value)
    crossgrad=-2*(Bm.T@D)*dKst
    innergrad=(D.T@D)*dKtt
    grad=crossgrad.T@N+2*innergrad@U
    grad=(grad-U*np.sum(grad*U,axis=1,keepdims=True))/norms
    return float(value),grad.ravel()
def outgoing(U):
    Kst,Ktt,_,_=kernels(U)
    return solve(Ktt,(B@Kst).T,assume_a='pos').T
'''
Path('/work/tensor_objective.py').write_text(code)
import sys
sys.path.insert(0,'/work')
from tensor_objective import objective
rng=np.random.default_rng(9)
R=rng.normal(size=(28,128))
value,grad=objective(R.ravel())
direction=rng.normal(size=R.size); direction/=np.linalg.norm(direction)
eps=1e-5
numerical=(objective(R.ravel()+eps*direction,False)-objective(R.ravel()-eps*direction,False))/(2*eps)
print('objective constant',constant,'random residual',value)
print('gradient directional check',numerical,grad@direction)
