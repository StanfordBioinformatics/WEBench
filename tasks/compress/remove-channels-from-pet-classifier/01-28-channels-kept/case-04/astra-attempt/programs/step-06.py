# WHY: Refine the weight-only tensor decomposition by allowing independent reduced-channel offsets.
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
d=np.load('/work/decomposition.npz')
R=d['R']; ev=d['ev']; E=d['E']
V=E*np.sqrt(ev)[None,:]
C=w['fc1_w']; gamma=w['bn6_gamma']; t=w['bn6_beta']/gamma
fn=np.sum(w['fc2_w']**2,axis=0)
ow=np.sqrt(.25+.75*fn/fn.mean())
def hc(p,t):
    t=np.asarray(t)
    ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    if p==0: return ph+t*ndtr(t)
    if p==1: return ndtr(t)
    return ph*eval_hermitenorm(p-2,-t)/np.sqrt(factorial(p))
def dhc(p,t):
    return np.exp(-t*t/2)/np.sqrt(2*np.pi)*eval_hermitenorm(p-1,-t)/np.sqrt(factorial(p))
powers=list(range(1,13))
Cp=[(ow[:,None]*C)*(gamma*hc(p,t))[None,:] for p in powers]
consts=np.array([np.sum((cp.T@cp)*R**p) for cp,p in zip(Cp,powers)])
const=consts.sum(); ridge=1e-7; k=28
def calc(x, details=False):
    X=x[:k*128].reshape(k,128); tb=x[k*128:]
    norms=np.linalg.norm(X,axis=1,keepdims=True); U=X/norms
    H=V@U.T; G=U@U.T
    qs=[hc(p,tb) for p in powers]
    K=sum(np.outer(q,q)*G**p for p,q in zip(powers,qs))+ridge*np.eye(k)
    M=sum((cp@H**p)*q[None,:] for p,q,cp in zip(powers,qs,Cp))
    B=cho_solve(cho_factor(K,lower=True,check_finite=False),M.T,check_finite=False).T
    value=const-np.sum(M*B)
    if details:
        errs=[]
        for p,q,cp,c0 in zip(powers,qs,Cp,consts):
            Bp=B*q[None,:]
            errs.append(c0+np.sum((Bp.T@Bp)*G**p)-2*np.sum((cp.T@Bp)*H**p))
        return value/const,U,B/ow[:,None],tb,np.array(errs)/const
    BB=B.T@B; grad=np.zeros_like(U); gt=np.zeros(k)
    for p,q,cp in zip(powers,qs,Cp):
        Bp=B*q[None,:]; PB=cp.T@B
        grad+=4*p*((BB*np.outer(q,q)*G**(p-1))@U-(PB*q[None,:]*H**(p-1)).T@V)
        gt+=2*dhc(p,tb)*((BB*G**p)@q-np.sum(PB*H**p,axis=0))
    grad=(grad-U*np.sum(grad*U,axis=1,keepdims=True))/norms
    return value/const,np.r_[grad.ravel(),gt]/const
def save(path,U,B,tb):
    T=(U/np.sqrt(ev)[None,:])@E.T
    A=w['conv6_w'].reshape(128,-1)/np.sqrt(w['bn6_var']+1e-5)[:,None]
    b=(w['conv6_b']-w['bn6_mean'])/np.sqrt(w['bn6_var']+1e-5)
    out={'conv6_w':(T@A).reshape(28,128,7,1),'conv6_b':T@b+tb,
         'fc1_w':B,'fc1_b':w['fc1_b']+C@(gamma*hc(0,t))-B@hc(0,tb)}
    np.savez(path,**{n:np.asarray(a,dtype=np.float64) for n,a in out.items()})
    return T
if __name__=='__main__':
    best=np.inf
    rng=np.random.default_rng(2026)
    for seed in range(6):
        start=time.time()
        U=d['U'].copy()
        if seed:
            U+=rng.normal(size=U.shape)*(.015 if seed<3 else .04)
        tb=np.full(k,float(d['t0']) if seed<3 else .5)
        x=np.r_[U.ravel(),tb]
        opt=minimize(calc,x,jac=True,method='L-BFGS-B',
                     bounds=[(None,None)]*(k*128)+[(-1.5,3.)]*k,
                     options={'maxiter':1800,'maxcor':25,'ftol':1e-12,'gtol':1e-7,'maxls':30})
        val,U,B,tb,errs=calc(opt.x,True)
        print('seed',seed,'relative residual',val,'order-1/2/3+',
              [errs[0],errs[1],sum(errs[2:])],'offsets',np.quantile(tb,[0,.25,.5,.75,1]),
              'iterations',opt.nit,'seconds',time.time()-start,flush=True)
        if val<best:
            best=val
            T=save('/work/answer.npz',U,B,tb)
            np.savez('/work/variable_decomposition.npz',U=U,B=B,T=T,tb=tb,
                     value=val,errors=errs,R=R,ev=ev,E=E)
    print('selected residual',best,flush=True)
'''
open('/work/variable_decompose.py','w').write(script)
exec(compile(script,'/work/variable_decompose.py','exec'))
