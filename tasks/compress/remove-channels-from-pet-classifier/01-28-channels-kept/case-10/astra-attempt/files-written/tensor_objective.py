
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
