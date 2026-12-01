# WHY: Optimize a robust tensor factorisation against two weight-derived covariance metrics.
from pathlib import Path
import numpy as np, sys, time
code=r'''
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
from scipy.special import ndtr
import factorize as old
S=old.S
Vsource=old.Vsource
H=old.H
Y=old.Y
ts=old.ts
As=old.As
lam=old.lam
N=old.N
ridge=old.ridge
C0=np.load('/work/tensor_metric.npz')['C']
C1=np.load('/work/calibrated_metric.npz')['C']
Cs=[C0,C1]
weights=np.array([.5,.5])
Cref=sum(w*C for w,C in zip(weights,Cs))
e,u=np.linalg.eigh(Cref)
U=u[:,::-1]*np.sqrt(e[::-1])[None,:]
invU=np.linalg.inv(U)
Rs=[invU@C for C in Cs]
Ps=[invU@C@invU.T for C in Cs]
Kss=sum(w*sum(lam[n]*As[n,:,None]*As[n,None,:]*C**(n+1) for n in range(N))
        for w,C in zip(weights,Cs))
constant=np.sum(Y*Kss)
sp=np.load('/work/tensor_metric.npz')['spatial']
dxweight=np.array([8]+[2*(8-d) for d in range(1,8)])/64
pool_linear=np.einsum('d,dpq->',dxweight,sp)/64
meanweight=1/pool_linear
def a0(x):
    return np.exp(-x*x/2)/np.sqrt(2*np.pi)+x*ndtr(x)
def unpack(x):
    X=x[:2048].reshape(16,128)
    norm=np.linalg.norm(X,axis=1,keepdims=True)
    return X/norm,x[2048:],norm
def evaluate(x,detail=False):
    B,t,norm=unpack(x)
    Ks=np.zeros((16,128)); Kc=np.zeros((16,16))
    cached=[]; means=[]
    for weight,R,P in zip(weights,Rs,Ps):
        Z=B@R
        D=B@P@B.T
        sd=np.sqrt(np.maximum(np.diag(D),1e-12))
        r=t/sd
        cs=Z/sd[:,None]
        cc=D/sd[:,None]/sd[None,:]
        A=old.coeff(r)
        Ad=old.coeff(r,True)
        Ac=A*sd[None,:]
        Ksm=np.zeros_like(Ks); Kcm=np.zeros_like(Kc)
        dcs=np.zeros_like(Ks); dcc=np.zeros_like(Kc)
        pts=np.ones_like(Ks); ptc=np.ones_like(Kc)
        for n in range(N):
            fs=lam[n]*Ac[n,:,None]*As[n,None,:]
            fc=lam[n]*Ac[n,:,None]*Ac[n,None,:]
            dcs+=(n+1)*fs*pts
            dcc+=(n+1)*fc*ptc
            pts*=cs; ptc*=cc
            Ksm+=fs*pts
            Kcm+=fc*ptc
        Ks+=weight*Ksm; Kc+=weight*Kcm
        means.append(sd*a0(r))
        cached.append((sd,r,cs,cc,A,Ad,Ac,dcs,dcc))
    means=np.array(means)
    mean=weights@means
    centered=means-mean
    Kmean=meanweight*np.einsum('m,mi,mj->ij',weights,centered,centered)
    Kc+=Kmean
    E=cho_solve(cho_factor(Kc+ridge*np.eye(16),lower=True),Ks)
    V=Vsource@E.T
    EY=E@Y
    loss=constant-np.sum(EY*Ks)
    if detail:
        return dict(B=B,t=t,V=V,alpha=B@invU,loss=loss/constant,means=means,
                    mean=mean,mean_penalty=np.sum((V.T@H@V)*Kmean)/constant)
    gKs=-2*EY
    gKc=EY@E.T
    dB=np.zeros_like(B); dt=np.zeros(16)
    for m,(weight,R,P,cache) in enumerate(zip(weights,Rs,Ps,cached)):
        sd,r,cs,cc,A,Ad,Ac,dcs,dcc=cache
        gcs=weight*gKs*dcs
        gcc=weight*gKc*dcc
        gradAc=np.zeros_like(Ac)
        for n in range(N):
            gradAc[n]=weight*lam[n]*(np.sum(gKs*As[n,None,:]*cs**(n+1),axis=1)
                            +2*np.sum(gKc*Ac[n,None,:]*cc**(n+1),axis=1))
        ds=np.sum(gradAc*(A-r[None,:]*Ad),axis=0)
        dt+=np.sum(gradAc*Ad,axis=0)
        ds-=np.sum(gcs*cs,axis=1)/sd
        ds-=2*np.sum(gcc*cc,axis=1)/sd
        gm=2*meanweight*weight*(gKc@centered[m])
        ds+=gm*np.exp(-r*r/2)/np.sqrt(2*np.pi)
        dt+=gm*ndtr(r)
        gD=gcc/sd[:,None]/sd[None,:]
        gD[np.diag_indices(16)]+=ds/(2*sd)
        gZ=gcs/sd[:,None]
        dB+=gZ@R.T+2*gD@B@P
    dX=(dB-B*np.sum(dB*B,axis=1,keepdims=True))/norm
    return loss/constant,np.r_[dX.ravel(),dt]/constant
def initialize(kind,seed):
    if kind=='previous':
        z=np.load('/work/factor_selected.npz')
        B=z['alpha']@U
        sd=np.linalg.norm(B,axis=1)
        return np.r_[(B/sd[:,None]).ravel(),z['t']/sd]
    rng=np.random.default_rng(seed)
    if kind=='signed':
        e,v=np.linalg.eigh(U.T@Y@U)
        B=np.r_[v[:,-8:].T,-v[:,-8:].T]
    else:
        w=np.sqrt(np.maximum(np.diag(Y),1e-12))
        inds=[int(rng.choice(128,p=w/w.sum()))]
        for j in range(15):
            d=np.maximum(1-np.max(Cref[:,inds],axis=1),1e-8)
            p=w*d*d
            inds.append(int(rng.choice(128,p=p/p.sum())))
        B=U[inds].copy()
        for i in range(40):
            assign=np.argmax(U@B.T,axis=1)
            B=np.array([np.sum(U[assign==c]*w[assign==c,None],axis=0) if np.any(assign==c) else B[c] for c in range(16)])
            B/=np.linalg.norm(B,axis=1,keepdims=True)
    return np.r_[B.ravel(),np.full(16,np.mean(ts))]
def run(kind,seed,maxiter=1500):
    x=initialize(kind,seed)
    result=minimize(evaluate,x,jac=True,method='L-BFGS-B',
         bounds=[(None,None)]*2048+[(-1.,1.5)]*16,
         options={'maxiter':maxiter,'ftol':1e-12,'gtol':1e-7,'maxls':40,'maxcor':20})
    d=evaluate(result.x,detail=True)
    path=f'/work/robust_{kind}_{seed}.npz'
    np.savez(path,x=result.x,**d)
    print(kind,seed,'iterations',result.nit,'loss',d['loss'],'mean penalty',d['mean_penalty'],flush=True)
    print('thresholds',np.round(d['t'],3),'fc1 norm',np.linalg.norm(d['V']),flush=True)
    return path
'''
Path('/work/factorize_multi.py').write_text(code)
sys.path.insert(0,'/work')
import factorize_multi as f
x=f.initialize('previous',0)
value,grad=f.evaluate(x)
rng=np.random.default_rng(1)
d=rng.normal(size=x.size);d/=np.linalg.norm(d)
eps=1e-5
fd=(f.evaluate(x+eps*d)[0]-f.evaluate(x-eps*d)[0])/(2*eps)
print('multi-metric gradient check',fd,grad@d)
print('unscaled linear spatial weight',f.pool_linear,'mean penalty weight',f.meanweight)
start=time.time()
for kind,seed in [('previous',0),('signed',0),('cluster',3),('cluster',4)]:
    f.run(kind,seed)
print('elapsed',time.time()-start)
