# WHY: Decompose spatially pooled weight tensors using kernel-overlap algebra; no image or hidden activation is evaluated.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
script=r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
import time
try:
    from threadpoolctl import threadpool_limits
    threadpool_limits(2)
except ImportError:
    pass
w=np.load('/work/weights.npz'); mt=np.load('/work/metrics.npz')
C=w['fc1_w']; gamma=w['bn6_gamma']; t=w['bn6_beta']/gamma
g5=w['bn5_gamma']; t5=w['bn5_beta']/g5
ph5=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
m5=g5*(ph5+t5*ndtr(t5))
v5=g5*g5*((1+t5*t5)*ndtr(t5)+t5*ph5)-m5*m5
coef=mt['coef']
S=coef[0]*np.diag(v5)+coef[2]*mt['S5']
a=w['conv6_w'][:,:,:,0]
def overlap_metric(S):
    mats=[]
    for shift in range(-6,7):
        M=np.zeros((128,128))
        positions=[z for z in range(8) if 0<=z+shift<8]
        for r in range(-3,4):
            r2=r-shift
            if -3<=r2<=3:
                frac=sum(0<=z+r<8 for z in positions)/len(positions)
                M+=frac*(a[:,:,r+3]@S@a[:,:,r2+3].T)
        mats.append(M)
    norm=np.sqrt(np.diag(mats[6]))
    return np.array(mats)/norm[None,:,None]/norm[None,None,:]
Rs=.5*overlap_metric(np.eye(128))+.5*overlap_metric(S)
R=Rs[6]
ev,E=np.linalg.eigh(R); order=np.argsort(ev)[::-1]; ev=ev[order]; E=E[:,order]
V=E*np.sqrt(ev)[None,:]
Vi=(E/np.sqrt(ev)[None,:]).T
L=Vi[None,:,:]@Rs@Vi.T[None,:,:]
VL=V[None,:,:]@L
fn=np.sum(w['fc2_w']**2,axis=0)
ow=np.sqrt(.25+.75*fn/fn.mean())
Cb=(ow[:,None]*C)*gamma[None,:]
CC=Cb.T@Cb
powers=np.arange(1,13)
def hc(p,t):
    t=np.asarray(t); ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    if p==0: return ph+t*ndtr(t)
    if p==1: return ndtr(t)
    return ph*eval_hermitenorm(p-2,-t)/np.sqrt(factorial(p))
def dhc(p,t):
    return np.exp(-t*t/2)/np.sqrt(2*np.pi)*eval_hermitenorm(p-1,-t)/np.sqrt(factorial(p))
alpha=np.array([hc(p,t) for p in powers])
cs=np.array([np.einsum('ij,lij,i,j->l',CC,Rs**p,al,al) for p,al in zip(powers,alpha)])
wp=(8-np.abs(np.arange(-6,7)))/64
cnpoint=cs[:,6].sum(); cnpool=(cs@wp).sum()
weights=.75*wp/cnpool
weights[6]+=.25/cnpoint
const=float((cs@weights).sum())
ridge=1e-9
k=28
def calc(x,details=False):
    X=x[:k*128].reshape(k,128); tb=x[k*128:]
    norms=np.linalg.norm(X,axis=1,keepdims=True); U=X/norms
    H=VL@U.T
    UL=U[None,:,:]@L
    G=UL@U.T
    qs=np.array([hc(p,tb) for p in powers])
    K=np.zeros((k,k)); J=np.zeros((128,k))
    for p,al,q in zip(powers,alpha,qs):
        K+=np.outer(q,q)*np.einsum('l,ljk->jk',weights,G**p)
        J+=(al[:,None]*q[None,:])*np.einsum('l,lij->ij',weights,H**p)
    K=(K+K.T)/2+ridge*np.eye(k)
    M=Cb@J
    B=cho_solve(cho_factor(K,lower=True,check_finite=False),M.T,check_finite=False).T
    val=const-np.sum(M*B)
    BB=B.T@B; PB=Cb.T@B
    if details:
        errs=np.empty_like(cs)
        for z,(p,al,q) in enumerate(zip(powers,alpha,qs)):
            errs[z]=cs[z]+np.einsum('jk,ljk->l',BB*np.outer(q,q),G**p)-2*np.einsum('ij,lij->l',PB*al[:,None]*q[None,:],H**p)
        return val,U,B/ow[:,None],tb,errs
    DG=np.zeros_like(G); DH=np.zeros_like(H); gt=np.zeros(k)
    for p,al,q in zip(powers,alpha,qs):
        GG=G**p; HH=H**p
        DG+=p*(BB*np.outer(q,q))[None,:,:]*G**(p-1)
        DH+=-2*p*(PB*al[:,None]*q[None,:])[None,:,:]*H**(p-1)
        jq=np.einsum('l,ljk,k->j',weights,GG*BB[None,:,:],q)-np.einsum('l,lij,ij,i->j',weights,HH,PB,al)
        gt+=2*dhc(p,tb)*jq
    # Derivatives of U L U^T and V L U^T, including both lag orientations.
    gu=np.einsum('l,lij->ij',weights,
                 (DG@U[None,:,:])@L.transpose(0,2,1)
                 +(DG.transpose(0,2,1)@U[None,:,:])@L
                 +DH.transpose(0,2,1)@VL)
    gu=(gu-U*np.sum(gu*U,axis=1,keepdims=True))/norms
    return val,np.r_[gu.ravel(),gt]

def save(path,U,B,tb):
    T=U@Vi
    A=w['conv6_w'].reshape(128,-1)/np.sqrt(w['bn6_var']+1e-5)[:,None]
    b=(w['conv6_b']-w['bn6_mean'])/np.sqrt(w['bn6_var']+1e-5)
    out={'conv6_w':(T@A).reshape(28,128,7,1),'conv6_b':T@b+tb,
         'fc1_w':B,'fc1_b':w['fc1_b']+C@(gamma*hc(0,t))-B@hc(0,tb)}
    np.savez(path,**{n:np.asarray(a,dtype=np.float64) for n,a in out.items()})
    return T

def init(seed):
    rng=np.random.default_rng(seed)
    importance=np.sum(Cb*Cb,axis=0)
    ids=[int(rng.choice(128,p=importance/importance.sum()))]
    for j in range(1,k):
        dist=np.maximum(2-2*np.max(V@V[ids].T,axis=1),0)
        prob=importance*dist
        ids.append(int(rng.choice(128,p=prob/prob.sum())))
    U=V[ids].copy()
    for z in range(50):
        assignment=np.argmax(V@U.T,axis=1)
        for j in range(k):
            mask=assignment==j
            if mask.any():
                U[j]=np.sum(V[mask]*importance[mask,None],axis=0)
                U[j]/=np.linalg.norm(U[j])
    return U

if __name__=='__main__':
    prior=np.load('/work/variable_decomposition.npz')
    U=prior['T']@V
    U/=np.linalg.norm(U,axis=1,keepdims=True)
    x=np.r_[U.ravel(),prior['tb']]
    rng=np.random.default_rng(17)
    f,g=calc(x)
    tests=[]
    for i in range(4):
        direction=rng.normal(size=x.shape); direction/=np.linalg.norm(direction)
        step=1e-5
        fd=(calc(x+step*direction)[0]-calc(x-step*direction)[0])/(2*step)
        tests.append((fd,float(g@direction),abs(fd-g@direction)))
    print('objective gradient checks',tests,flush=True)
    print('point/pool tensor norms',cnpoint,cnpool,'pool/point ratio',cnpool/cnpoint,flush=True)
    best=np.inf
    for seed in range(8):
        start=time.time()
        if seed==0:
            startx=x
        else:
            startx=np.r_[init(seed+30).ravel(),np.full(k,.15)]
        print('seed',seed,'initial',calc(startx)[0],flush=True)
        opt=minimize(calc,startx,jac=True,method='L-BFGS-B',
                     bounds=[(None,None)]*(k*128)+[(-1.5,3.)]*k,
                     options={'maxiter':1800,'maxcor':25,'ftol':2e-12,'gtol':1e-7,'maxls':30})
        val,U,B,tb,errs=calc(opt.x,True)
        print('seed',seed,'combined residual',val,'point residual',errs[:,6].sum()/cnpoint,
              'pooled residual',(errs@wp).sum()/cnpool,'offsets',np.quantile(tb,[0,.5,1]),
              'iterations',opt.nit,'seconds',time.time()-start,flush=True)
        if val<best:
            best=val
            T=save('/work/answer.npz',U,B,tb)
            np.savez('/work/pooled_decomposition.npz',U=U,B=B,T=T,tb=tb,value=val,
                     errors=errs,R=R,ev=ev,E=E,Rs=Rs,weights=weights)
    print('selected combined weight residual',best,flush=True)
'''
open('/work/pooled_decompose.py','w').write(script)
exec(compile(script,'/work/pooled_decompose.py','exec'))
