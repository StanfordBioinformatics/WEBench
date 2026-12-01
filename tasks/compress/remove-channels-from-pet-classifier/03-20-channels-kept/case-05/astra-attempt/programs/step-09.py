# WHY: Build spatial covariance operators from weights and define a pooled/local tensor objective.
import numpy as np
from pathlib import Path
V=np.load("/work/weights.npz");P=np.load("/work/metric_parts.npz");M=np.load("/work/metric.npz")
sd=np.sqrt(V["bn6_var"].astype(float)+1e-5)
A=V["conv6_w"].astype(float).reshape(128,128,7)/sd[:,None,None]
off=np.arange(-3,4);rho=float(M["rho"])
mask=np.array([[0<=y+int(r)<8 for r in off] for y in range(8)],float)
mu=np.einsum("icr,c,yr->iy",A,P["mu5"],mask)
mu-=mu.mean(axis=1,keepdims=True)
AC=np.einsum("icr,cd,jds->irjs",A,P["C5"],A,optimize=True)
K=np.empty((8,8,128,128))
for y in range(8):
    for z in range(8):
        T=rho**np.abs(y-z+off[:,None]-off[None,:])
        T*=mask[y,:,None]*mask[z,None,:]
        K[y,z]=np.einsum("irjs,rs->ij",AC,T,optimize=True)
v=np.mean(np.stack([np.diag(K[y,y]) for y in range(8)]),axis=0)+np.mean(mu*mu,axis=1)
scale=1/np.sqrt(v)
K*=scale[None,None,:,None]*scale[None,None,None,:]
mu*=scale[:,None]
R=np.mean(np.stack([K[y,y] for y in range(8)]),axis=0)+mu@mu.T/8
print("reference metric consistency",np.max(np.abs(R-M["R"])))
np.savez("/work/spatial_metric.npz",K=K,mu=mu)
code=r'''
import numpy as np
from scipy.special import ndtr,eval_hermitenorm,factorial
from scipy.linalg import cho_factor,cho_solve
from tensor_compressor import TensorCompressor

class SpatialCompressor:
    def __init__(self,order=16):
        self.base=TensorCompressor(order,task_metric=True)
        self.N=order;self.fact=factorial(np.arange(order+1))
        P=np.load("/work/spatial_metric.npz")
        self.K=P["K"];self.mu=P["mu"].T
        self.Kdiag=np.stack([self.K[y,y] for y in range(8)])
        self.Dinv=self.base.Dinv
        self.F=self.base.F
        self.ridge=1e-5
        V=self.base.V
        gamma=V["bn6_gamma"].astype(float)
        self.source_t=V["bn6_beta"].astype(float)/gamma
        v=np.stack([np.diag(self.K[y,y]) for y in range(8)])
        m=self.mu+self.source_t[None,:]
        self.a,self.am,self.av=self.coefficients(m,v)
        self.a*=gamma[None,None,:]
        self.source_mean=self.a[0].mean(axis=0)
        rx=np.load("/work/objective_metrics.npz")["horizontal"]
        self.hx=np.array([(8+2*sum((8-d)*rx[d]**n for d in range(1,8)))/64
                          for n in range(order+1)])
        FF=self.F.T@self.F
        prod=self.a[1,:,None,:,None]*self.a[1,None,:,None,:]*self.K
        local=np.sum(FF*np.mean(np.stack([prod[y,y] for y in range(8)]),axis=0))
        pooled=np.sum(FF*np.mean(prod,axis=(0,1)))*self.hx[1]
        self.poolscale=local/pooled
        self.spatial_weights=np.zeros((order+1,8,8))
        for n in range(1,order+1):
            self.spatial_weights[n]=.5*self.poolscale*self.hx[n]/64+.5*np.eye(8)/8
        self.const=0.
        self.target_orders=[]
        for n in range(1,order+1):
            prod=self.a[n,:,None,:,None]*self.a[n,None,:,None,:]*(self.K**n)
            val=self.fact[n]*np.einsum("yz,yzik,ik->",self.spatial_weights[n],prod,FF)
            self.target_orders.append(val);self.const+=val

    def coefficients(self,m,v):
        s=np.sqrt(np.maximum(v,1e-12));t=m/s
        p=np.exp(-t*t/2)/np.sqrt(2*np.pi);q=ndtr(t)
        a=np.zeros((self.N+1,)+m.shape);am=np.zeros_like(a);av=np.zeros_like(a)
        for n in range(self.N+1):
            if n==0:
                c=p+t*q;dc=q
            elif n==1:
                c=q;dc=p
            else:
                c=p*eval_hermitenorm(n-2,-t)/self.fact[n]
                dc=p*eval_hermitenorm(n-1,-t)/self.fact[n]
            a[n]=s**(1-n)*c
            am[n]=s**(-n)*dc
            av[n]=.5*s**(-n-1)*((1-n)*c-t*dc)
        return a,am,av

    def objective(self,x,detail=False):
        E,t,norms=self.base.unpack(x)
        R=E@self.Dinv
        m=self.mu@R.T+t[None,:]
        v=np.einsum("ji,yik,jk->yj",R,self.Kdiag,R,optimize=True)
        a,am,av=self.coefficients(m,v)
        C=self.K@R.T
        S=np.einsum("ji,yzik->yzjk",R,C,optimize=True)
        Kss=np.eye(20)*self.ridge
        Kts=np.zeros((128,20))
        for n in range(1,self.N+1):
            ww=self.fact[n]*self.spatial_weights[n]
            Kss+=np.einsum("yz,yj,zk,yzjk->jk",ww,a[n],a[n],S**n,optimize=True)
            Kts+=np.einsum("yz,yi,zj,yzij->ij",ww,self.a[n],a[n],C**n,optimize=True)
        H=self.F@Kts
        B=cho_solve(cho_factor(Kss,lower=True),H.T).T
        loss=self.const-np.sum(B*H)
        BB=B.T@B;J=-2*self.F.T@B
        gS=np.zeros_like(S);gC=np.zeros_like(C)
        ga=np.zeros_like(a)
        pieces=[]
        for n in range(1,self.N+1):
            ww=self.fact[n]*self.spatial_weights[n]
            SS=S**n;CC=C**n
            gS+=n*ww[:,:,None,None]*BB[None,None,:,:]*a[n,:,None,:,None]*a[n,None,:,None,:]*(S**(n-1))
            gC+=n*ww[:,:,None,None]*J[None,None,:,:]*self.a[n,:,None,:,None]*a[n,None,:,None,:]*(C**(n-1))
            ga[n]+=2*np.einsum("yz,jk,zk,yzjk->yj",ww,BB,a[n],SS,optimize=True)
            ga[n]+=np.einsum("yz,ij,yi,yzij->zj",ww,J,self.a[n],CC,optimize=True)
            if detail:
                ss=np.einsum("yz,jk,yj,zk,yzjk->",ww,BB,a[n],a[n],SS,optimize=True)
                ts=np.einsum("yz,ij,yi,zj,yzij->",ww,J,self.a[n],a[n],CC,optimize=True)
                pieces.append(self.target_orders[n-1]+ss+ts)
        gR=2*np.einsum("yzjk,yzik->ji",gS,C,optimize=True)
        gR+=np.einsum("yzij,yzik->jk",gC,self.K,optimize=True)
        gm=np.sum(ga*am,axis=0);gv=np.sum(ga*av,axis=0)
        gR+=gm.T@self.mu
        gR+=2*np.einsum("yj,jk,yki->ji",gv,R,self.Kdiag,optimize=True)
        gt=np.sum(gm,axis=0)
        gE=gR@self.Dinv.T
        gEr=(gE-np.sum(gE*E,axis=1,keepdims=True)*E)/norms[:,None]
        grad=np.r_[gEr.ravel(),gt]
        if detail:
            return loss,grad,self.base.Ginv@B,R,t,a[0].mean(axis=0),np.array(pieces)
        return loss,grad

    def save(self,x,path):
        loss,grad,B,R,t,mean,pieces=self.objective(x,True)
        V=self.base.V
        sd=np.sqrt(V["bn6_var"].astype(float)+1e-5)
        A=V["conv6_w"].astype(float).reshape(128,-1)/sd[:,None]
        b=(V["conv6_b"]-V["bn6_mean"]).astype(float)/sd
        bias=V["fc1_b"].astype(float)+self.base.Fraw@self.source_mean-B@mean
        np.savez(path,conv6_w=(R@A).reshape(20,128,7,1).astype(np.float64),
                 conv6_b=(R@b+t).astype(np.float64),
                 fc1_w=B.astype(np.float64),fc1_b=bias.astype(np.float64))
        return loss,pieces,np.linalg.norm(B),np.linalg.norm(R@A)
'''
Path("/work/spatial_compressor.py").write_text(code)
import sys,time
sys.path.insert(0,"/work")
from spatial_compressor import SpatialCompressor
start=time.time();sc=SpatialCompressor()
x=np.load("/work/opt_task_pair.npy")
f,g=sc.objective(x)
rng=np.random.default_rng(174)
for j in range(3):
    d=rng.normal(size=x.shape);d/=np.linalg.norm(d);eps=2e-5
    fd=(sc.objective(x+eps*d)[0]-sc.objective(x-eps*d)[0])/(2*eps)
    print("spatial weight-objective gradient",j,g@d,fd)
print("spatial objective",f,"target energy",sc.const,"pool scale",sc.poolscale,
      "seconds",time.time()-start)
