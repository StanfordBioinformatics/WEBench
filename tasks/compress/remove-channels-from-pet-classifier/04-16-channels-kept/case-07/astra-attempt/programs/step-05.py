# WHY: Implement and optimize a low-rank factorisation of weight tensors, without behavioral examples.
import numpy as np, time
from scipy.special import ndtr, eval_hermitenorm, factorial
from pathlib import Path
M=np.load('/work/tensor_metric.npz')
sp=M['spatial']
v=np.diag(sp[0])
corr=np.clip(sp/np.sqrt(v[None,:,None]*v[None,None,:]),-1,1)
dxweight=np.array([8]+[2*(8-d) for d in range(1,8)])/64
amp=np.sqrt(v[:,None]*v[None,:])
lam=np.array([np.einsum('d,pq,dpq->',dxweight,amp,corr**n)/64 for n in range(1,13)])
lam/=lam[0]
np.save('/work/order_weights.npy',lam)
print('normalized spatial tensor weights',lam)
code=r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
S=np.load('/work/source_arrays.npz')
M=np.load('/work/tensor_metric.npz')
U=M['U']
C=M['C']
lam=np.load('/work/order_weights.npy')
F=S['fc1_w'].astype(float)
g=S['bn6_gamma'].astype(float)
ts=S['bn6_beta'].astype(float)/g
Vsource=F*g[None,:]
G=S['fc2_w'].astype(float)
G-=G.mean(axis=0,keepdims=True)
GG=G.T@G
H=GG+np.diag(np.diag(GG))
Y=Vsource.T@H@Vsource
ridge=1e-3
N=len(lam)
def coeff(t,derivative=False):
    p=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    A=[]
    for n in range(1,N+1):
        if derivative:
            a=p if n==1 else p*eval_hermitenorm(n-1,-t)/np.sqrt(factorial(n))
        else:
            a=ndtr(t) if n==1 else p*eval_hermitenorm(n-2,-t)/np.sqrt(factorial(n))
        A.append(a)
    return np.array(A)
As=coeff(ts)
Kss=sum(lam[n]*As[n,:,None]*As[n,None,:]*C**(n+1) for n in range(N))
constant=np.sum(Y*Kss)
def unpack(x):
    X=x[:16*U.shape[1]].reshape(16,-1)
    norm=np.linalg.norm(X,axis=1,keepdims=True)
    return X/norm,x[16*U.shape[1]:],norm
def evaluate(x,grad=True,detail=False):
    B,t,norm=unpack(x)
    Ac=coeff(t)
    Dc=coeff(t,True)
    cs=B@U.T
    cc=B@B.T
    Ks=np.zeros((16,128))
    Kc=np.zeros((16,16))
    ds=np.zeros_like(Ks)
    dc=np.zeros_like(Kc)
    pts=np.ones_like(Ks)
    ptc=np.ones_like(Kc)
    for n in range(N):
        facs=lam[n]*Ac[n,:,None]*As[n,None,:]
        facc=lam[n]*Ac[n,:,None]*Ac[n,None,:]
        ds+=(n+1)*facs*pts
        dc+=(n+1)*facc*ptc
        pts=pts*cs
        ptc=ptc*cc
        Ks+=facs*pts
        Kc+=facc*ptc
    chol=cho_factor(Kc+ridge*np.eye(16),lower=True)
    E=cho_solve(chol,Ks)
    V=Vsource@E.T
    EY=E@Y
    loss=constant-np.sum(EY*Ks)
    if detail:
        orders=[]
        for n in range(N):
            C0=As[n,:,None]*As[n,None,:]*C**(n+1)
            C1=Ac[n,:,None]*As[n,None,:]*cs**(n+1)
            C2=Ac[n,:,None]*Ac[n,None,:]*cc**(n+1)
            base=np.sum(Y*C0)
            err=base-2*np.sum((V.T@H@Vsource)*C1)+np.sum((V.T@H@V)*C2)
            orders.append((base,err))
        return B,t,V,loss/constant,np.array(orders)
    dKs=-2*EY
    dKc=EY@E.T
    dB=(dKs*ds)@U+2*(dKc*dc)@B
    dt=np.zeros(16)
    for n in range(N):
        dt+=np.sum(dKs*(lam[n]*Dc[n,:,None]*As[n,None,:]*cs**(n+1)),axis=1)
        dt+=2*np.sum(dKc*(lam[n]*Dc[n,:,None]*Ac[n,None,:]*cc**(n+1)),axis=1)
    dX=(dB-B*np.sum(dB*B,axis=1,keepdims=True))/norm
    return loss/constant,np.r_[dX.ravel(),dt]/constant
def initialize(kind,seed):
    rng=np.random.default_rng(seed)
    if kind=='signed':
        e,v=np.linalg.eigh(U.T@Y@U)
        B=np.r_[v[:,-8:].T,-v[:,-8:].T]
    else:
        w=np.sqrt(np.maximum(np.diag(Y),1e-12))
        inds=[int(rng.choice(128,p=w/w.sum()))]
        for j in range(15):
            dist=np.maximum(1-np.max(C[:,inds],axis=1),1e-8)
            p=w*dist**2
            inds.append(int(rng.choice(128,p=p/p.sum())))
        B=U[inds].copy()
        for j in range(30):
            assign=np.argmax(U@B.T,axis=1)
            Bnew=np.array([np.sum(U[assign==c]*w[assign==c,None],axis=0) if np.any(assign==c) else B[c] for c in range(16)])
            Bnew/=np.linalg.norm(Bnew,axis=1,keepdims=True)
            if np.max(np.abs(Bnew-B))<1e-8: break
            B=Bnew
    return np.r_[B.ravel(),np.full(16,np.mean(ts))]
def run(kind,seed,maxiter=1200):
    x=initialize(kind,seed)
    result=minimize(evaluate,x,jac=True,method='L-BFGS-B',
        bounds=[(None,None)]*(16*U.shape[1])+[(-1.,1.5)]*16,
        options={'maxiter':maxiter,'ftol':1e-12,'gtol':2e-7,'maxls':30,'maxcor':15})
    B,t,V,loss,orders=evaluate(result.x,detail=True)
    path=f'/work/factor_{kind}_{seed}.npz'
    np.savez(path,B=B,t=t,V=V,x=result.x,loss=loss,orders=orders)
    print(kind,seed,'iterations',result.nit,'loss',loss,'message',result.message,flush=True)
    print('thresholds',np.round(t,3),'V norm',np.linalg.norm(V),flush=True)
    print('order-relative residuals',np.round(orders[:,1]/orders[:,0],5),flush=True)
    return path
'''
Path('/work/factorize.py').write_text(code)
import sys
sys.path.insert(0,'/work')
import factorize as f
x=f.initialize('signed',0)
value,grad=f.evaluate(x)
rng=np.random.default_rng(0)
direction=rng.normal(size=x.size); direction/=np.linalg.norm(direction)
eps=1e-5
fd=(f.evaluate(x+eps*direction)[0]-f.evaluate(x-eps*direction)[0])/(2*eps)
print('analytical gradient check',fd,grad@direction)
start=time.time()
for kind,seed in [('signed',0),('cluster',1),('cluster',2)]:
    f.run(kind,seed,1200)
print('seconds',time.time()-start)
