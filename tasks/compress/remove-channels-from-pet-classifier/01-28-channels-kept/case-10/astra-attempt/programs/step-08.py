# WHY: Define a refined parameter-tensor factorization with a blended weight metric, quadratic-trace preservation, and adjustable offsets.
import numpy as np, math, sys
from scipy.special import ndtr, eval_hermitenorm
from pathlib import Path
A=np.load('/work/source_weights.npz'); Z=np.load('/work/tensor_setup.npz')
G=np.load('/work/geometry.npz'); C=np.load('/work/metric_templates.npz')
base=Z['N']@Z['N'].T
metric=.5*base+.5*C['corr']
e,v=np.linalg.eigh(metric)
N=v[:,::-1]*np.sqrt(np.maximum(e[::-1],1e-12))
T=np.linalg.solve(N,G['F']/A['bn6_gamma'][:,None])
tb=np.linalg.solve(N,(G['b']-A['bn6_beta'])/A['bn6_gamma'])
np.savez('/work/tensor_setup_v2.npz',N=N,T=T,tb=tb,B=Z['B'],Bm=Z['Bm'],L=Z['L'],
         cs=Z['cs'],degrees=Z['degrees'],t=Z['t'],trace_weight=1.,ridge_floor=.0003)
code=r'''
import numpy as np, math
from scipy.linalg import solve
from scipy.special import ndtr, eval_hermitenorm
Z=np.load('/work/tensor_setup_v2.npz')
N=Z['N']; B=Z['B']; Bm=Z['Bm']; cs=Z['cs']; degrees=Z['degrees']
trace_weight=float(Z['trace_weight']); ridge_floor=float(Z['ridge_floor'])
ss=N@N.T
Kss=sum((cs[j,:,None]*cs[j,None,:])*ss**int(p) for j,p in enumerate(degrees))
Kss+=trace_weight*np.outer(cs[1],cs[1])
constant=float(np.sum((Bm.T@Bm)*Kss))
def coefficients(t):
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    c=np.array([ndtr(t) if p==1 else phi*eval_hermitenorm(int(p)-2,-t)/np.sqrt(float(math.factorial(int(p)))) for p in degrees])
    dc=np.array([phi if p==1 else phi*eval_hermitenorm(int(p)-1,-t)/np.sqrt(float(math.factorial(int(p)))) for p in degrees])
    mean=phi+t*ndtr(t)
    var=(1+t*t)*ndtr(t)+t*phi-mean*mean
    dvar=2*mean*(1-ndtr(t))
    ridge=ridge_floor+var-np.sum(c*c,axis=0)
    dridge=dvar-2*np.sum(c*dc,axis=0)
    return c,dc,ridge,dridge,mean
def unpack(x):
    k=len(x)//129
    raw=x[:k*128].reshape(k,128)
    norms=np.linalg.norm(raw,axis=1,keepdims=True)
    return raw/norms,x[k*128:],norms
def components(U,t):
    c,dc,ridge,dridge,mean=coefficients(t)
    cross=N@U.T; inner=U@U.T
    cp=[np.ones_like(cross)]; ip=[np.ones_like(inner)]
    for p in degrees:
        cp.append(cp[-1]*cross); ip.append(ip[-1]*inner)
    Kst=sum(cs[j,:,None]*c[j,None,:]*cp[int(p)] for j,p in enumerate(degrees))
    Ktt=sum(np.outer(c[j],c[j])*ip[int(p)] for j,p in enumerate(degrees))
    Kst+=trace_weight*np.outer(cs[1],c[1])
    Ktt+=trace_weight*np.outer(c[1],c[1])+np.diag(ridge)
    return Kst,Ktt,c,dc,dridge,mean,cp,ip
def objective(x, need_gradient=True):
    U,t,norms=unpack(x)
    Kst,Ktt,c,dc,dridge,mean,cp,ip=components(U,t)
    E=Bm@Kst
    D=solve(Ktt,E.T,assume_a='pos').T
    value=constant-np.sum(E*D)
    if not need_gradient: return float(value)
    Hst=Bm.T@D; Htt=D.T@D
    gU=np.zeros_like(U); gt=np.zeros_like(t)
    dCross=np.zeros_like(cp[0]); dInner=np.zeros_like(ip[0])
    for j,p in enumerate(degrees):
        p=int(p)
        dCross+=p*cs[j,:,None]*c[j,None,:]*cp[p-1]
        dInner+=p*np.outer(c[j],c[j])*ip[p-1]
        gt-=2*dc[j]*np.sum(Hst*cs[j,:,None]*cp[p],axis=0)
        gt+=2*dc[j]*np.sum(Htt*c[j,None,:]*ip[p],axis=1)
    gU=(-2*Hst*dCross).T@N+2*(Htt*dInner)@U
    gU=(gU-U*np.sum(gU*U,axis=1,keepdims=True))/norms
    gt-=2*trace_weight*dc[1]*np.sum(Hst*cs[1,:,None],axis=0)
    gt+=2*trace_weight*dc[1]*(Htt@c[1])
    gt+=dridge*np.diag(Htt)
    return float(value),np.concatenate([gU.ravel(),gt])
def outgoing(U,t):
    Kst,Ktt,*_=components(U,t)
    return solve(Ktt,(B@Kst).T,assume_a='pos').T
'''
Path('/work/tensor_objective_v2.py').write_text(code)
sys.path.insert(0,'/work')
from tensor_objective_v2 import objective
old=np.load('/work/factor_clusters.npz')
R=np.linalg.solve(Z['N'].T,old['U'].T).T@N
sc=np.linalg.norm(R,axis=1)
R/=sc[:,None]
x=np.r_[R.ravel(),np.full(28,float(Z['t0']))/sc]
val,grad=objective(x)
rng=np.random.default_rng(42)
for component in ['directions','offsets','both']:
    d=rng.normal(size=len(x))
    if component=='directions': d[-28:]=0
    if component=='offsets': d[:-28]=0
    d/=np.linalg.norm(d)
    eps=1e-5
    num=(objective(x+eps*d,False)-objective(x-eps*d,False))/(2*eps)
    print('gradient',component,'analytic',grad@d,'finite difference',num)
print('initial refined tensor objective',val)
np.save('/work/v2_initial.npy',x)
