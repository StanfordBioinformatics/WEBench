# WHY: Implement and optimize a 16-channel factorization of polynomial weight tensors, with exact BN folding at export.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
code = r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, gammaln
from scipy.optimize import minimize

def coeff(t,N):
    t=np.asarray(t)
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    c=np.empty((N+1,len(t))); dc=np.empty_like(c)
    c[0]=phi+t*ndtr(t); dc[0]=ndtr(t)
    c[1]=ndtr(t); dc[1]=phi
    for n in range(2,N+1):
        fac=np.exp(-.5*gammaln(n+1))
        c[n]=phi*eval_hermitenorm(n-2,-t)*fac
        dc[n]=phi*eval_hermitenorm(n-1,-t)*fac
    return c,dc

class TensorFactor:
    def __init__(self,D,C,N=20,ridge=3e-4):
        self.D=D; self.C=C; self.N=N; self.ridge=ridge
        ev,V=np.linalg.eigh(C)
        self.P=V*np.sqrt(np.maximum(ev,1e-10))[None,:]
        self.Pinv=np.linalg.inv(self.P)
        self.F=D["fc1_w"]*D["bn6_gamma"][None,:]
        E=D["fc2_w"]-D["fc2_w"].mean(0)
        self.H=np.eye(128)+E.T@E
        self.J=self.F.T@self.H@self.F
        self.t=D["bn6_beta"]/D["bn6_gamma"]
        self.co,_=coeff(self.t,N)
        K=np.zeros_like(C)
        for n in range(1,N+1):
            K+=np.outer(self.co[n],self.co[n])*C**n
        self.const=np.sum(self.J*K)
        self.calls=0

    def unpack(self,x):
        V=x[:16*128].reshape(16,128)
        norm=np.linalg.norm(V,axis=1)
        U=V/norm[:,None]
        return U,x[16*128:],norm

    def fg(self,x,details=False):
        U,t,norm=self.unpack(x)
        cp,dp=coeff(t,self.N)
        R=self.P@U.T
        S=U@U.T
        Kxs=np.zeros_like(R); Kss=np.zeros_like(S)
        dR=np.zeros_like(R); dS=np.zeros_like(S)
        dtR=np.zeros_like(R); dtS=np.zeros_like(S)
        Rp=np.ones_like(R); Sp=np.ones_like(S)
        for n in range(1,self.N+1):
            oc=np.outer(self.co[n],cp[n]); cc=np.outer(cp[n],cp[n])
            dR+=n*oc*Rp
            dS+=n*cc*Sp
            Rp=Rp*R; Sp=Sp*S
            Kxs+=oc*Rp; Kss+=cc*Sp
            dtR+=np.outer(self.co[n],dp[n])*Rp
            dtS+=np.outer(dp[n],cp[n])*Sp
        X=np.linalg.solve(Kss+self.ridge*np.eye(16),Kxs.T).T
        JX=self.J@X
        val=self.const-np.sum(JX*Kxs)
        eR=-2*JX; eS=X.T@JX
        gU=(eR*dR).T@self.P+2*(eS*dS)@U
        gt=np.sum(eR*dtR,axis=0)+2*np.sum(eS*dtS,axis=1)
        gV=(gU-np.sum(gU*U,axis=1)[:,None]*U)/norm[:,None]
        grad=np.r_[gV.ravel(),gt]
        self.calls+=1
        if details:
            return val/self.const,U,t,self.F@X,X,Kxs,Kss
        return val/self.const,grad/self.const

    def initial(self,seed,kind="cluster"):
        rng=np.random.default_rng(seed)
        if kind=="svd":
            M=(self.F*self.co[1])@self.P
            _,_,vh=np.linalg.svd(M,full_matrices=False)
            U=vh[:16].copy()
            U*=rng.choice([-1,1],size=16)[:,None]
            t=np.full(16,.8)
        else:
            # Weighted spherical k-means is a decomposition of filter directions only.
            weights=np.sqrt(np.maximum(np.diag(self.J),1e-12))
            ids=[int(np.argmax(weights))]
            for j in range(1,16):
                dist=np.maximum(0,1-np.max(self.C[:,ids],axis=1))
                prob=weights*dist**2
                ids.append(int(rng.choice(128,p=prob/prob.sum())))
            U=self.P[ids].copy()
            for it in range(40):
                labels=(self.P@U.T).argmax(1)
                for j in range(16):
                    sel=labels==j
                    if np.any(sel):
                        v=(self.P[sel]*weights[sel,None]).sum(0)
                        U[j]=v/np.linalg.norm(v)
            t=np.full(16,np.mean(self.t))
        return np.r_[U.ravel(),t]

    def export(self,x,path):
        val,U,t,B,*_=self.fg(x,True)
        T=U@self.Pinv
        D=self.D
        Q=D["conv6_w"].reshape(128,-1)/np.sqrt(D["bn6_var"][:,None]+1e-5)
        c=(D["conv6_b"]-D["bn6_mean"])/np.sqrt(D["bn6_var"]+1e-5)
        cp,_=coeff(t,self.N)
        out=dict(conv6_w=(T@Q).reshape(16,128,7,1),
                 conv6_b=T@c+t,
                 fc1_w=B,
                 fc1_b=D["fc1_b"]+self.F@self.co[0]-B@cp[0])
        np.savez(path,**{k:np.asarray(v,np.float64) for k,v in out.items()})
        return val,T,B,t
'''
open("/work/tensor_factor.py","w").write(code)
import sys,time
sys.path.insert(0,"/work")
from tensor_factor import TensorFactor
from scipy.optimize import minimize, check_grad
import numpy as np
D=dict(np.load("/work/source_weights.npz"))
C=np.load("/work/metric.npz")["C"]
obj=TensorFactor(D,C)
x=obj.initial(1,"cluster")
rng=np.random.default_rng(42)
direction=rng.normal(size=x.size);direction/=np.linalg.norm(direction)
f,g=obj.fg(x)
eps=1e-5
fd=(obj.fg(x+eps*direction)[0]-obj.fg(x-eps*direction)[0])/(2*eps)
print("directional derivative analytic/finite-difference",g@direction,fd)
best=None
for run,(seed,kind) in enumerate([(1,"cluster"),(2,"cluster"),(3,"svd")]):
    x=obj.initial(seed,kind)
    start=time.time()
    res=minimize(obj.fg,x,jac=True,method="L-BFGS-B",
                 bounds=[(None,None)]*(16*128)+[(-.75,3.0)]*16,
                 options={"maxiter":650,"ftol":2e-11,"gtol":1e-7,"maxcor":30})
    val,T,B,t=obj.export(res.x,f"/work/tensor_candidate_{run}.npz")
    np.savez(f"/work/tensor_state_{run}.npz",x=res.x,C=C,objective=val)
    print("run",run,kind,"iterations",res.nit,"seconds",round(time.time()-start,2),
          "relative weight-tensor residual",val,"thresholds",np.round(t,3),
          "max output weight",np.abs(B).max(),"max mixture norm",np.linalg.norm(T,axis=1).max(),
          "status",res.message)
    if best is None or val<best[0]:best=(val,res.x.copy(),run)
obj.export(best[1],"/work/answer.npz")
np.savez("/work/best_tensor_state.npz",x=best[1],C=C,objective=best[0],run=best[2])
print("selected by weight-tensor objective",best[0],best[2])
