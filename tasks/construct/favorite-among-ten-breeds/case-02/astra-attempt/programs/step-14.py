# WHY: Define stationary weight-Gram metrics and analytic centering rules for joint channel/spatial kernel projection.
import numpy as np
code=r'''
import numpy as np
from algebra import stencil
from compression import factor_weights
from paired import paired_factor_weights

C0=1/np.sqrt(2*np.pi)

def scale_from_direction(m,beta):
    # Inverse of the fixed homogeneous norm-completion rule below.
    return np.maximum(np.sqrt(np.maximum(m*(m-beta),.0025))/C0,.05)

def direction_from_scale(gamma,beta):
    return .5*(beta+np.sqrt(beta*beta+4*C0*C0*gamma*gamma))

class PixelMetric:
    def __init__(self,coef):
        self.coef=coef
        self.u=[np.array([1,1,1])/np.sqrt(3),
                np.array([1,-1,0])/np.sqrt(2),
                np.array([1,1,-2])/np.sqrt(6)]
        self.spec=[]
        for ci,lens in [(0,[0,.5,1.,2.,4.,8.,32.]),(1,[0,2.,32.]),(2,[0,2.,32.])]:
            for ell in lens: self.spec.append((ci,ell))
        self.n=3; self.cache={}
    def cov(self,dy,dx):
        key=(int(dy),int(dx))
        if key in self.cache: return self.cache[key]
        r2=dy*dy+dx*dx
        val=np.zeros((3,3))
        for coef,(ci,ell) in zip(self.coef,self.spec):
            k=float(r2==0) if ell==0 else np.exp(-r2/(2*ell*ell))
            val+=coef*k*np.outer(self.u[ci],self.u[ci])
        self.cache[key]=val
        return val

def patch_metric(metric,p,q):
    # C-major, then stencil-position ordering.
    n=metric.n
    ans=np.empty((n,len(p),n,len(q)))
    for i,u in enumerate(p):
        for j,v in enumerate(q):
            ans[:,i,:,j]=metric.cov(int(u[0]-v[0]),int(u[1]-v[1]))
    return ans.reshape(n*len(p),n*len(q))

class ConvMetric:
    def __init__(self,w,beta,previous,stride=2):
        self.w=w; self.beta=beta; self.previous=previous; self.stride=stride
        self.n=w.shape[0]; self.pos=stencil(w.shape[2],w.shape[3]).astype(int)
        self.flat=w.reshape(self.n,-1)
        self.cache={}; self.pre_cache={}
        self.G0=self.pre(0,0)
        self.gamma=np.sqrt(np.maximum(np.diag(self.G0),1e-12))
        t=beta/self.gamma
        v=np.clip((.5-1/(2*np.pi))+C0*t,.05,.95)
        self.std=self.gamma*np.sqrt(v)
        self.direction=direction_from_scale(self.gamma,beta)
    def pre(self,dy,dx):
        key=(int(dy),int(dx))
        if key in self.pre_cache: return self.pre_cache[key]
        neg=(-key[0],-key[1])
        if neg in self.pre_cache: return self.pre_cache[neg].T
        shifted=self.pos+np.array([self.stride*dy,self.stride*dx])
        cov=patch_metric(self.previous,shifted,self.pos)
        val=self.flat@cov@self.flat.T
        self.pre_cache[key]=val
        return val
    def cov(self,dy,dx):
        key=(int(dy),int(dx))
        if key in self.cache: return self.cache[key]
        neg=(-key[0],-key[1])
        if neg in self.cache: return self.cache[neg].T
        corr=self.pre(dy,dx)/np.outer(self.gamma,self.gamma)
        corr=np.clip(corr,-1,1)
        # Positive sums and Schur products preserve PSD over every finite stencil.
        val=(.733*corr+.267*corr*corr)*np.outer(self.std,self.std)
        self.cache[key]=val
        return val

def choose_factor(A,rank,B,name):
    U,V=factor_weights(A,rank,B,strength=.8,seeds=16,name=name+' direct')
    b1=np.linalg.norm(A-U@V,axis=1)
    U2,V2,b2=paired_factor_weights(A,rank,B,seeds=16,name=name+' paired')
    norms=np.maximum(np.linalg.norm(A,axis=1),1e-10)
    imp=np.maximum(np.linalg.norm(B,axis=0),1e-10)
    rw=np.clip((imp/np.median(imp))**.35,.5,2.)/(norms/np.median(norms))**.25
    s1=np.sum((rw*b1)**2); s2=np.sum((rw*b2)**2)
    # Prefer direct merges unless the paired bound is materially smaller.
    paired=s2<.95*s1
    print(name,'bound norm direct/paired',np.sqrt(s1),np.sqrt(s2),'selected',('paired' if paired else 'direct'))
    return (U2,V2,'paired') if paired else (U,V,'direct')

def project_and_compress(sourcew,srcpos,dstpos,metric,beta,mout,rank,B,gain_limits,name):
    n,inc=sourcew.shape[:2]
    flat=sourcew.reshape(n,-1)
    Ct=patch_metric(metric,dstpos,dstpos)
    Cts=patch_metric(metric,dstpos,srcpos)
    reg=.002*np.trace(Ct)/len(Ct)
    Creg=Ct+reg*np.eye(len(Ct))
    projected=np.linalg.solve(Creg,Cts@flat.T).T
    norm=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',projected,Ct,projected,optimize=True),1e-12))
    desired=scale_from_direction(mout,beta)
    gain=np.clip(desired/norm,*gain_limits)
    projected*=gain[:,None]
    L=np.linalg.cholesky(Creg)
    A=np.c_[projected@L,beta]
    U,V,kind=choose_factor(A,rank,B,name)
    newflat=np.linalg.solve(L.T,V[:,:-1].T).T
    newbeta=V[:,-1]
    gamma=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',newflat,Ct,newflat,optimize=True),1e-12))
    direction=direction_from_scale(gamma,newbeta)
    print(name,'projection gain quantiles',np.percentile(gain,[0,25,50,75,100]),
          'new scale quantiles',np.percentile(gamma,[0,25,50,75,100]))
    return newflat,newbeta,U,direction,kind
'''
open('/work/weight_metrics.py','w').write(code)
print('Wrote /work/weight_metrics.py')
