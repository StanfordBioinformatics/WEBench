# WHY: Implement and verify derivatives for a finite weight-tensor factorization objective.
import numpy as np
from scipy.special import ndtr
import math
code = r'''
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize
import math

def coeff(t, degree=8):
    t=np.asarray(t)
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    H=[np.ones_like(t),t.copy()]
    for n in range(2,degree):
        H.append(t*H[-1]-(n-1)*H[-2])
    c=[ndtr(t)]
    dc=[phi]
    for n in range(2,degree+1):
        c.append((-1)**n*phi*H[n-2]/np.sqrt(float(math.factorial(n))))
        dc.append((-1)**(n+1)*phi*H[n-1]/np.sqrt(float(math.factorial(n))))
    return np.array(c),np.array(dc),phi+t*ndtr(t)

def spherical_init(X,B,k,seed):
    rng=np.random.default_rng(seed)
    wt=np.sum(B*B,axis=0)
    ids=[int(rng.choice(len(X),p=wt/wt.sum()))]
    dist=np.maximum(1-X@X[ids[0]],0)
    for j in range(1,k):
        pr=wt*dist**2
        ids.append(int(rng.choice(len(X),p=pr/pr.sum())))
        dist=np.minimum(dist,np.maximum(1-X@X[ids[-1]],0))
    V=X[ids].copy()
    for _ in range(60):
        lab=np.argmax(X@V.T,axis=1)
        Vnew=np.stack([(X[lab==j]*wt[lab==j,None]).sum(0) if np.any(lab==j) else V[j] for j in range(k)])
        Vnew/=np.linalg.norm(Vnew,axis=1)[:,None]
        if np.max(np.abs(Vnew-V))<1e-10:
            break
        V=Vnew
    return V

class TensorFactor:
    def __init__(self,X,B,t,metric,degree=8,ridge=1e-4):
        self.X=X
        self.B=B
        self.L=np.linalg.cholesky(metric).T
        self.Bm=self.L@B
        self.c,self.dc,self.mu=coeff(t,degree)
        self.degree=degree
        self.ridge=ridge
        self.Q=X@X.T
        G=self.Bm.T@self.Bm
        self.const=sum(np.sum(G*np.outer(self.c[p-1],self.c[p-1])*self.Q**p) for p in range(1,degree+1))
        self.k=24
        self.dim=X.shape[1]
        self.calls=0
    def calc(self,z,detail=False):
        raw=z[:self.k*self.dim].reshape(self.k,self.dim)
        norm=np.linalg.norm(raw,axis=1)
        V=raw/norm[:,None]
        t=z[self.k*self.dim:]
        c,dc,mu=coeff(t,self.degree)
        Z=self.X@V.T
        R=V@V.T
        Ksc=np.zeros((len(self.X),self.k))
        Kcc=np.eye(self.k)*self.ridge
        for p in range(1,self.degree+1):
            Ksc+=np.outer(self.c[p-1],c[p-1])*Z**p
            Kcc+=np.outer(c[p-1],c[p-1])*R**p
        C=np.linalg.solve(Kcc,(self.B@Ksc).T).T
        Cm=self.L@C
        Gsc=self.Bm.T@Cm
        Gcc=Cm.T@Cm
        loss=self.const-2*np.sum(Gsc*Ksc)+np.sum(Gcc*Kcc)
        gv=np.zeros_like(V)
        gt=np.zeros(self.k)
        pieces=[]
        for p in range(1,self.degree+1):
            sc=np.outer(self.c[p-1],c[p-1])
            cc=np.outer(c[p-1],c[p-1])
            gv+=-2*p*(Gsc*sc*Z**(p-1)).T@self.X
            gv+=2*p*(Gcc*cc*R**(p-1))@V
            gt+=-2*dc[p-1]*np.sum(Gsc*self.c[p-1,:,None]*Z**p,axis=0)
            gt+=2*dc[p-1]*np.sum(Gcc*c[p-1,None,:]*R**p,axis=1)
            if detail:
                constp=np.sum((self.Bm.T@self.Bm)*np.outer(self.c[p-1],self.c[p-1])*self.Q**p)
                pieces.append(constp-2*np.sum(Gsc*sc*Z**p)+np.sum(Gcc*cc*R**p))
        gv=(gv-np.sum(gv*V,axis=1)[:,None]*V)/norm[:,None]
        grad=np.r_[gv.ravel(),gt]/self.const
        self.calls+=1
        if detail:
            return loss/self.const,V,t,C,np.array(pieces)/self.const,mu
        return loss/self.const,grad

def optimize(obj,V,t0,iterations=600,variable_bias=True):
    z=np.r_[V.ravel(),np.full(obj.k,t0)]
    bounds=[(None,None)]*(obj.k*obj.dim)+[(-0.65,0.65) if variable_bias else (t0,t0)]*obj.k
    return minimize(obj.calc,z,jac=True,method='L-BFGS-B',bounds=bounds,
                    options=dict(maxiter=iterations,ftol=2e-12,gtol=2e-7,maxcor=15))
'''
open('/work/tensor_factor.py','w').write(code)
import sys
sys.path.insert(0,'/work')
from tensor_factor import TensorFactor,spherical_init
T=np.load('/work/tensor_source.npz')
S=np.load('/work/source_weights.npz')
O=S['fc2_w'].astype(float)
H=O.T@O
metric=.5*np.eye(128)+.5*H/(np.trace(H)/128)
obj=TensorFactor(T['X'],T['B'],T['t'],metric)
V=spherical_init(T['X'],obj.Bm,24,7)
z=np.r_[V.ravel(),np.full(24,float(T['t0']))]
v,g=obj.calc(z)
rng=np.random.default_rng(6)
for j in rng.choice(len(z),6,replace=False):
    zp=z.copy(); zm=z.copy(); zp[j]+=1e-5; zm[j]-=1e-5
    numeric=(obj.calc(zp)[0]-obj.calc(zm)[0])/2e-5
    print('gradient',int(j),g[j],numeric)
print('initial relative tensor loss',v)
np.save('/work/output_metric.npy',metric)
