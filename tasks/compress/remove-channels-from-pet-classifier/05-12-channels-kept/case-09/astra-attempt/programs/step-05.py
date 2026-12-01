# WHY: Build and optimize the final weights-only factorization with pooling and head-aware metrics.
import numpy as np
from scipy.linalg import svd, eigh
from scipy.optimize import minimize
from pathlib import Path
program = r'''
import numpy as np
from scipy.linalg import svd, eigh
from scipy.optimize import minimize
from scipy.special import ndtr
import time
W=np.load('/work/source_weights.npz')
k=12
gamma=W['bn6_gamma'].astype(float)
scale=gamma/np.sqrt(W['bn6_var']+1e-5)
A=W['conv6_w'].astype(float).reshape(128,128,7)*scale[:,None,None]
b=(W['conv6_b']-W['bn6_mean'])*scale+W['bn6_beta']
F=W['fc1_w'].astype(float)
F2=W['fc2_w'].astype(float)
# Channel metric is a regularized Gram matrix of the preceding convolution's filters.
A5=W['conv5_w'].astype(float).reshape(128,-1)
A5/=np.linalg.norm(A5,axis=1)[:,None]
g5=W['bn5_gamma'].astype(float)
channel=(0.5*np.eye(128)+0.5*(A5@A5.T))*g5[:,None]*g5[None,:]
ec,uc=eigh(channel)
Cs=(uc*np.sqrt(ec))@uc.T
Ci=(uc/np.sqrt(ec))@uc.T
# A fixed smoothness prior on the seven taps; not estimated from images.
S=0.5**np.abs(np.arange(7)[:,None]-np.arange(7)[None,:])
es,us=eigh(S)
Ss=(us*np.sqrt(es))@us.T
Si=(us/np.sqrt(es))@us.T
Aw=np.einsum('ij,ojr,rs->ois',Cs,A,Ss,optimize=True).reshape(128,-1)
n=np.linalg.norm(Aw,axis=1)
R=Aw/n[:,None]
ur,sr,Q=svd(R,full_matrices=False)
X=ur*sr
H=F2.T@F2
H+=np.diag(np.diag(H))
H/=np.trace(H)/128
eh,uh=eigh(H)
J=(uh*np.sqrt(eh))@uh.T
Ji=(uh/np.sqrt(eh))@uh.T
C=J@F*n[None,:]
L=C@X
Lnorm2=np.sum(L**2)
G=X@X.T
Cnorm2=np.sum((C.T@C)*G**2)
P=np.load('/work/geometry.npz')['P']
S8=0.5**np.abs(np.arange(8)[:,None]-np.arange(8)[None,:])
Kt=Si@(P.T@S8@P)@Si
Q3=Q.reshape(128,128,7)
M=np.einsum('icr,rs,jcs->ij',Q3,Kt,Q3,optimize=True)
M*=Lnorm2/np.sum((L@M)*L)
M=0.25*np.eye(128)+0.75*M
em,um=eigh(M)
Ms=(um*np.sqrt(em))@um.T
Mi=(um/np.sqrt(em))@um.T
ul,sl,vl=svd(L@Ms,full_matrices=False)
D0=ul[:,:k]*sl[:k]
V0=vl[:k]@Mi
nv=np.linalg.norm(V0,axis=1)
D0*=nv
V0/=nv[:,None]
lam=0.25
reg=0.0005
def unpack(z):
    D=z[:128*k].reshape(128,k)
    raw=z[128*k:256*k].reshape(k,128)
    norms=np.linalg.norm(raw,axis=1)
    V=raw/norms[:,None]
    s=z[256*k:]
    return D,raw,norms,V,s
def terms(D,V,s):
    resid=D@V-L
    e1=np.sum((resid@M)*resid)
    Hc=V@V.T
    Kc=X@V.T
    E=D*s
    e2=Cnorm2+np.sum((E.T@E)*Hc**2)-2*np.sum((C.T@E)*Kc**2)
    er=reg*np.sum(D**2)
    return e1,e2,er
def obj(z):
    D,raw,norms,V,s=unpack(z)
    resid=D@V-L
    residM=resid@M
    e1=np.sum(residM*resid)
    Hc=V@V.T
    Kc=X@V.T
    E=D*s
    EE=E.T@E
    CE=C.T@E
    e2=Cnorm2+np.sum(EE*Hc**2)-2*np.sum(CE*Kc**2)
    gD=2*residM@V.T
    gV=2*D.T@residM
    gE=2*(E@(Hc**2)-C@(Kc**2))
    gV+=lam*4*((EE*Hc)@V-(CE*Kc).T@X)
    gD+=lam*gE*s+2*reg*D
    gs=lam*np.sum(gE*D,axis=0)
    graw=(gV-np.sum(gV*V,axis=1)[:,None]*V)/norms[:,None]
    grad=np.concatenate([gD.ravel(),graw.ravel(),gs])
    return (e1+lam*e2+reg*np.sum(D**2))/Lnorm2,grad/Lnorm2
bounds=[(None,None)]*(256*k)+[(0,2)]*k
'''
Path('/work/factor_core.py').write_text(program)
exec(compile(program,'/work/factor_core.py','exec'))
solutions=[]
for seed in range(6):
    rng=np.random.default_rng(seed+100)
    D,V=D0.copy(),V0.copy()
    if seed:
        rot=np.linalg.qr(rng.normal(size=(k,k)))[0]
        D=D@rot
        V=rot.T@V
        norms=np.linalg.norm(V,axis=1)
        D*=norms
        V/=norms[:,None]
    for j in range(k):
        if np.sum((C.T@D[:,j])*(X@V[j])**2)<0:
            D[:,j]*=-1
            V[j]*=-1
    z=np.concatenate([D.ravel(),V.ravel(),np.full(k,.25)])
    start=time.time()
    res=minimize(obj,z,jac=True,method='L-BFGS-B',bounds=bounds,
                 options={'maxiter':12000,'ftol':1e-12,'gtol':1e-7,'maxcor':30})
    D,_,_,V,s=unpack(res.x)
    e1,e2,er=terms(D,V,s)
    print('seed',seed,'iterations',res.nit,'seconds',round(time.time()-start,1),
          'objective',res.fun,'linear error',e1/Lnorm2,
          'second-order error',e2/Cnorm2,'D norm',np.linalg.norm(D),
          'V min singular value',svd(V,compute_uv=False)[-1],
          's',np.round(s,3),flush=True)
    np.savez(f'/work/final_factors_{seed}.npz',D=D,V=V,s=s,Q=Q,X=X,n=n,
             Cs=Cs,Ci=Ci,Ss=Ss,Si=Si,J=J,Ji=Ji,objective=res.fun,
             e1=e1,e2=e2,er=er,source_linear_norm2=Lnorm2,source_second_norm2=Cnorm2)
    solutions.append((res.fun,seed))
best=min(solutions)[1]
Path('/work/best_factor_seed.txt').write_text(str(best))
print('best weight-product objective',min(solutions))
print('gamma / metric row norm quantiles',np.quantile(gamma/n,[0,.1,.5,.9,1]))
