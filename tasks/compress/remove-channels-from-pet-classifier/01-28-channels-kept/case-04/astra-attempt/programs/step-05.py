# WHY: Construct a 28-channel candidate by decomposing tensors made solely from source weights and BN parameters.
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

w=np.load('/work/weights.npz')
metrics=np.load('/work/metrics.npz')
R=0.5*metrics['raw']+0.5*metrics['mixture']
ev,E=np.linalg.eigh(R)
order=np.argsort(ev)[::-1]
ev=ev[order]; E=E[:,order]
V=E*np.sqrt(ev)[None,:]
C=w['fc1_w']; gamma=w['bn6_gamma']; t=w['bn6_beta']/gamma
t0=float(np.mean(t))
fn=np.sum(w['fc2_w']**2,axis=0)
ow=np.sqrt(.25+.75*fn/fn.mean())
def hc(p,t):
    t=np.asarray(t)
    ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    if p==0: return ph+t*ndtr(t)
    if p==1: return ndtr(t)
    return ph*eval_hermitenorm(p-2,-t)/np.sqrt(factorial(p))
powers=list(range(1,7))
Cp=[(ow[:,None]*C)*(gamma*hc(p,t))[None,:] for p in powers]
qp=np.array([hc(p,t0) for p in powers])
consts=np.array([np.sum((cp.T@cp)*R**p) for cp,p in zip(Cp,powers)])
const=consts.sum()
ridge=1e-7
k=28
def calc(x, details=False):
    X=x.reshape(k,128)
    norms=np.linalg.norm(X,axis=1,keepdims=True)
    U=X/norms
    H=V@U.T
    G=U@U.T
    K=sum(q*q*G**p for p,q in zip(powers,qp))+ridge*np.eye(k)
    M=sum(q*(cp@H**p) for p,q,cp in zip(powers,qp,Cp))
    B=cho_solve(cho_factor(K,lower=True,check_finite=False),M.T,check_finite=False).T
    value=const-np.sum(M*B)
    if details:
        errs=[]
        for p,q,cp,c0 in zip(powers,qp,Cp,consts):
            errs.append(c0+q*q*np.sum((B.T@B)*G**p)-2*q*np.sum((cp.T@B)*H**p))
        return value/const,U,B/ow[:,None],np.array(errs)/const
    BB=B.T@B
    grad=np.zeros_like(U)
    for p,q,cp in zip(powers,qp,Cp):
        grad+=4*p*(q*q*((BB*G**(p-1))@U)-q*((cp.T@B)*H**(p-1)).T@V)
    grad=(grad-U*np.sum(grad*U,axis=1,keepdims=True))/norms
    return value/const,grad.ravel()/const

importance=np.sum((C*gamma[None,:])**2,axis=0)
def initial(seed):
    rng=np.random.default_rng(seed)
    ids=[int(rng.choice(128,p=importance/importance.sum()))]
    for j in range(1,k):
        dist=2-2*np.max(V@V[ids].T,axis=1)
        prob=importance*np.maximum(dist,0)
        ids.append(int(rng.choice(128,p=prob/prob.sum())))
    U=V[ids].copy()
    for z in range(60):
        assign=np.argmax(V@U.T,axis=1)
        new=U.copy()
        for j in range(k):
            mask=assign==j
            if mask.any():
                new[j]=np.sum(V[mask]*importance[mask,None],axis=0)
                new[j]/=np.linalg.norm(new[j])
        if np.max(np.abs(new-U))<1e-10: break
        U=new
    return U

def save_candidate(path,U,B):
    # Transform the reduced directions back into combinations of the standardized source filters.
    T=(U/np.sqrt(ev)[None,:])@E.T
    A=w['conv6_w'].reshape(128,-1)/np.sqrt(w['bn6_var']+1e-5)[:,None]
    b=(w['conv6_b']-w['bn6_mean'])/np.sqrt(w['bn6_var']+1e-5)
    out={
        'conv6_w':(T@A).reshape(28,128,7,1),
        'conv6_b':T@b+t0,
        'fc1_w':B,
        'fc1_b':w['fc1_b']+C@(gamma*hc(0,t))-B@np.full(28,hc(0,t0))
    }
    np.savez(path,**{n:np.asarray(a,dtype=np.float64) for n,a in out.items()})
    return T,out

if __name__=='__main__':
    best=np.inf
    print('tensor norm fractions by order',consts/const,'reference offset',t0,flush=True)
    for seed in range(4):
        start=time.time()
        init=initial(seed)
        print('seed',seed,'initial residual',calc(init.ravel(),True)[0],flush=True)
        opt=minimize(calc,init.ravel(),jac=True,method='L-BFGS-B',
                     options={'maxiter':1400,'maxcor':20,'ftol':1e-12,'gtol':2e-7,'maxls':30})
        val,U,B,errors=calc(opt.x,True)
        T,out=save_candidate('/work/tensor_seed%d.npz'%seed,U,B)
        print('seed',seed,'residual',val,'per order',errors,'iterations',opt.nit,
              'message',opt.message,'seconds',time.time()-start,
              'source-combination norms',np.quantile(np.linalg.norm(T,axis=1),[0,.5,1]),flush=True)
        if val<best:
            best=val
            np.savez('/work/decomposition.npz',U=U,B=B,T=T,value=val,errors=errors,
                     R=R,ev=ev,E=E,t0=t0)
            save_candidate('/work/answer.npz',U,B)
    print('selected weight-tensor residual',best,flush=True)
'''
open('/work/decompose.py','w').write(script)
exec(compile(script,'/work/decompose.py','exec'))
