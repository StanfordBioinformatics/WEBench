# WHY: Factor pooled polynomial coefficient tensors; gradients and all objectives depend solely on weight arrays and the stated covariance metric.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
code=r'''
import numpy as np
from scipy.optimize import minimize
from tensor_factor import coeff

class PooledFactor:
    def __init__(self,D,geometry,N=16,ridge=5e-5):
        self.D=D;self.N=N;self.ridge=ridge
        self.G=np.asarray(geometry["Gs"]);self.edge=np.asarray(geometry["edge"])
        self.C=np.asarray(geometry["C"]);self.h=np.asarray(geometry["h"])
        self.F=D["fc1_w"]*D["bn6_gamma"][None,:]
        E=D["fc2_w"]-D["fc2_w"].mean(0)
        self.H=np.eye(128)+E.T@E
        self.J=self.F.T@self.H@self.F
        ev,V=np.linalg.eigh(self.C)
        self.P=V*np.sqrt(np.maximum(ev,1e-10))[None,:]
        self.Pinv=np.linalg.inv(self.P)
        self.t=D["bn6_beta"]/D["bn6_gamma"]
        self.sv=np.array([np.diag(self.G[r,r]) for r in range(8)])
        self.sm=self.t[None,:]+self.edge.T
        self.sz,_,_,self.smean=self.zcoeff(self.sv,self.sm)
        K=np.zeros((128,128))
        gp=np.ones_like(self.G)
        self.energies=[]
        for n in range(1,N+1):
            gp*=self.G
            kn=np.sum(self.sz[n,:,None,:,None]*self.sz[n,None,:,None,:]*gp,axis=(0,1))*self.h[n]/64
            K+=kn
            self.energies.append(np.sum(self.J*kn))
        self.const=np.sum(self.J*K)
        self.calls=0

    def zcoeff(self,var,mean):
        sd=np.sqrt(np.maximum(var,1e-12))
        t=mean/sd
        c,dc=coeff(t.ravel(),self.N)
        c=c.reshape((self.N+1,)+t.shape)
        dc=dc.reshape(c.shape)
        z=np.zeros_like(c);dm=np.zeros_like(c);dv=np.zeros_like(c)
        for n in range(1,self.N+1):
            z[n]=sd**(1-n)*c[n]
            dm[n]=sd**(-n)*dc[n]
            dv[n]=.5*sd**(-n-1)*((1-n)*c[n]-t*dc[n])
        return z,dm,dv,(sd*c[0]).mean(0)

    def unpack(self,x):
        V=x[:2048].reshape(16,128)
        norm=np.linalg.norm(V,axis=1)
        U=V/norm[:,None]
        T=U@self.Pinv
        return U,T,x[2048:],norm

    def fg(self,x,details=False):
        U,T,b,norm=self.unpack(x)
        R=(self.G.reshape(-1,128)@T.T).reshape(8,8,128,16)
        S=np.matmul(T,R)
        var=np.array([np.diag(S[r,r]) for r in range(8)])
        mean=b[None,:]+self.edge.T@T.T
        z,dm,dv,pmean=self.zcoeff(var,mean)
        Kxs=np.zeros((128,16));Kss=np.zeros((16,16))
        dR=np.zeros_like(R);dS=np.zeros_like(S)
        rm=np.zeros_like(R);rv=np.zeros_like(R)
        sm=np.zeros_like(S);sv=np.zeros_like(S)
        rp=np.ones_like(R);sp=np.ones_like(S)
        for n in range(1,self.N+1):
            weight=self.h[n]/64
            a=self.sz[n,:,None,:,None]
            cr=z[n,:,None,:,None]
            cs=z[n,None,:,None,:]
            rc=weight*a*cs;sc=weight*cr*cs
            dR+=n*rc*rp;dS+=n*sc*sp
            rp*=R;sp*=S
            Kxs+=np.sum(rc*rp,axis=(0,1))
            Kss+=np.sum(sc*sp,axis=(0,1))
            rm+=weight*a*dm[n,None,:,None,:]*rp
            rv+=weight*a*dv[n,None,:,None,:]*rp
            sm+=weight*dm[n,:,None,:,None]*cs*sp
            sv+=weight*dv[n,:,None,:,None]*cs*sp
        X=np.linalg.solve(Kss+self.ridge*np.eye(16),Kxs.T).T
        JX=self.J@X
        val=self.const-np.sum(JX*Kxs)
        eR=-2*JX;eS=X.T@JX
        er=eR[None,None,:,:];es=eS[None,None,:,:]
        gT=np.einsum("rsia,rsil->al",er*dR,self.G,optimize=True)
        gT+=2*np.einsum("rsab,rsib->ai",es*dS,R,optimize=True)
        gm=np.sum(er*rm,axis=(0,2))+2*np.sum(es*sm,axis=(1,3))
        gv=np.sum(er*rv,axis=(0,2))+2*np.sum(es*sv,axis=(1,3))
        gT+=gm.T@self.edge.T
        for r in range(8):
            gT+=2*gv[r,:,None]*(T@self.G[r,r])
        gb=gm.sum(0)
        gU=gT@self.Pinv.T
        gV=(gU-np.sum(gU*U,axis=1)[:,None]*U)/norm[:,None]
        self.calls+=1
        if details:
            return val/self.const,T,b,self.F@X,pmean,Kxs,Kss
        return val/self.const,np.r_[gV.ravel(),gb]/self.const

    def convert(self,T,b):
        U=T@self.P
        norm=np.linalg.norm(U,axis=1)
        return np.r_[(U/norm[:,None]).ravel(),b/norm]

    def export(self,x,path):
        val,T,b,B,pmean,*_=self.fg(x,True)
        D=self.D
        Q=D["conv6_w"].reshape(128,-1)/np.sqrt(D["bn6_var"][:,None]+1e-5)
        c=(D["conv6_b"]-D["bn6_mean"])/np.sqrt(D["bn6_var"]+1e-5)
        out=dict(conv6_w=(T@Q).reshape(16,128,7,1),
                 conv6_b=T@c+b,fc1_w=B,
                 fc1_b=D["fc1_b"]+self.F@self.smean-B@pmean)
        np.savez(path,**{k:np.asarray(v,np.float64) for k,v in out.items()})
        return val,T,B,b
'''
open("/work/pooled_factor.py","w").write(code)
import sys,time
sys.path.insert(0,"/work")
from tensor_factor import TensorFactor
from pooled_factor import PooledFactor
from scipy.optimize import minimize
import numpy as np
D=dict(np.load("/work/source_weights.npz"))
geometry=dict(np.load("/work/pooled_geometry.npz"))
obj=PooledFactor(D,geometry,N=16)
prior=TensorFactor(D,np.load("/work/metric.npz")["C"])
old=np.load("/work/best_tensor_state.npz")["x"]
_,U,b,*_=prior.fg(old,True)
x=obj.convert(U@prior.Pinv,b)
f,g=obj.fg(x)
rng=np.random.default_rng(32)
v=rng.normal(size=x.size);v/=np.linalg.norm(v)
eps=1e-5
fd=(obj.fg(x+eps*v)[0]-obj.fg(x-eps*v)[0])/(2*eps)
print("pooled tensor energies",np.round(obj.energies[:8],4),
      "linear fraction",obj.energies[0]/sum(obj.energies))
print("starting objective",f,"gradient analytic/finite-difference",g@v,fd)
best=None
for run in range(3):
    state=np.load(f"/work/tensor_state_{run}.npz")["x"]
    _,u,b,*_=prior.fg(state,True)
    x=obj.convert(u@prior.Pinv,b)
    start=time.time()
    res=minimize(obj.fg,x,jac=True,method="L-BFGS-B",
                 bounds=[(None,None)]*2048+[(-.75,4)]*16,
                 options={"maxiter":550,"ftol":1e-10,"gtol":2e-7,"maxcor":25})
    val,T,B,b=obj.export(res.x,f"/work/pooled_candidate_{run}.npz")
    np.savez(f"/work/pooled_state_{run}.npz",x=res.x,objective=val)
    print("run",run,"seconds",round(time.time()-start,2),"iterations",res.nit,
          "pooled relative tensor residual",val,"thresholds",np.round(b,3),
          "max mixture norm",np.linalg.norm(T,axis=1).max(),"status",res.message)
    if best is None or val<best[0]:best=(val,res.x.copy(),run)
np.savez("/work/best_pooled_state.npz",x=best[1],objective=best[0],run=best[2])
obj.export(best[1],"/work/answer.npz")
print("selected by pooled weight objective",best[0],best[2])
