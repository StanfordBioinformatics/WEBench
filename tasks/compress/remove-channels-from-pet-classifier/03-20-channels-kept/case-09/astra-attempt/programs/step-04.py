# WHY: Implement and optimize a 20-component factorization of weight outer-product tensors; no network is run.
import numpy as np
from pathlib import Path
code = r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve

def coeff(t, order=6):
    ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    a=np.stack([ndtr(t) if m==1 else ph*eval_hermitenorm(m-2,-t)/np.sqrt(factorial(m))
                for m in range(1,order+1)],axis=1)
    da=np.stack([ph if m==1 else ph*eval_hermitenorm(m-1,-t)/np.sqrt(factorial(m))
                 for m in range(1,order+1)],axis=1)
    return a,da

def normal_mean(t):
    return np.exp(-t*t/2)/np.sqrt(2*np.pi)+t*ndtr(t)

class TensorFactor:
    def __init__(self, mix=.5, decay=.5, ridge=1e-4, metric=True):
        d=np.load("/work/geometry.npz")
        self.B=d["B"]
        self.C=(1-mix)*d["Ciso"]+mix*d["Cup"]
        e,Q=np.linalg.eigh(self.C)
        self.U=Q[:,::-1]*np.sqrt(np.maximum(e[::-1],1e-12))
        self.Ui=np.linalg.inv(self.U)
        self.a=d["a"]
        self.tau=d["tau"]
        P=d["P"] if metric else np.eye(128)
        e,Q=np.linalg.eigh(P)
        self.R=(Q*np.sqrt(np.maximum(e,0)))@Q.T
        self.Bp=self.R@self.B
        self.weights=decay**np.arange(6)
        self.ridge=ridge
        G=self.Bp.T@self.Bp
        self.energy=np.array([np.sum(G*np.outer(self.a[:,m-1],self.a[:,m-1])*self.C**m)
                              for m in range(1,7)])
        self.total=self.energy@self.weights
        self.calls=0

    def unpack(self,x):
        Z=x[:20*128].reshape(20,128)
        norm=np.linalg.norm(Z,axis=1,keepdims=True)
        return Z/np.maximum(norm,1e-12),x[20*128:],norm

    def evaluate(self,x,details=False):
        V,t,r=self.unpack(x)
        at,dat=coeff(t)
        D=self.U@V.T
        E=V@V.T
        Q=np.zeros((128,20)); H=np.zeros((20,20))
        dQ=np.zeros_like(Q); dH=np.zeros_like(H)
        tdQ=np.zeros_like(Q); tdH=np.zeros_like(H)
        for j,w in enumerate(self.weights):
            m=j+1
            source=self.a[:,j,None]
            target=at[None,:,j]
            Q+=w*source*target*D**m
            H+=w*np.outer(at[:,j],at[:,j])*E**m
            dQ+=w*m*source*target*D**(m-1)
            dH+=w*m*np.outer(at[:,j],at[:,j])*E**(m-1)
            tdQ+=w*source*dat[None,:,j]*D**m
            tdH+=w*np.outer(dat[:,j],at[:,j])*E**m
        H.flat[::21]+=self.ridge
        ch=cho_factor(H,lower=True,check_finite=False)
        M=self.Bp@Q
        Bc=cho_solve(ch,M.T,check_finite=False).T
        loss=self.total-np.sum(M*Bc)
        cross=self.Bp.T@Bc
        same=Bc.T@Bc
        gV=(-2*cross*dQ).T@self.U + 2*(same*dH)@V
        gt=-2*np.sum(cross*tdQ,axis=0)+2*np.sum(same*tdH,axis=1)
        gZ=(gV-V*np.sum(gV*V,axis=1,keepdims=True))/np.maximum(r,1e-12)
        grad=np.r_[gZ.ravel(),gt]/self.total
        if details:
            Bout=cho_solve(ch,(self.B@Q).T,check_finite=False).T
            errs=[]
            for j in range(6):
                m=j+1
                xcross=self.Bp.T@Bc
                xx=Bc.T@Bc
                er=self.energy[j]-2*np.sum(xcross*np.outer(self.a[:,j],at[:,j])*D**m)
                er+=np.sum(xx*np.outer(at[:,j],at[:,j])*E**m)
                errs.append(er)
            return V,t,Bout,np.array(errs),loss/self.total
        self.calls+=1
        return loss/self.total,grad

    def initial(self,seed=0):
        rng=np.random.default_rng(seed)
        wt=np.linalg.norm(self.Bp,axis=0)
        U=self.U
        inds=[rng.choice(128,p=wt/wt.sum())]
        for j in range(1,20):
            ds=np.maximum(1-np.max(U@U[inds].T,axis=1),0)
            prob=wt*ds**2
            inds.append(rng.choice(128,p=prob/prob.sum()))
        V=U[inds].copy()
        for it in range(50):
            lab=np.argmax(U@V.T,axis=1)
            Vn=np.array([(U[lab==j]*wt[lab==j,None]).sum(axis=0)
                          if np.any(lab==j) else V[j] for j in range(20)])
            Vn/=np.linalg.norm(Vn,axis=1,keepdims=True)
            if np.linalg.norm(Vn-V)<1e-9: break
            V=Vn
        return np.r_[V.ravel(),np.full(20,.25)]

    def optimize(self,seed=0,maxiter=1500):
        x0=self.initial(seed)
        start=self.evaluate(x0)[0]
        res=minimize(self.evaluate,x0,jac=True,method="L-BFGS-B",
                     bounds=[(None,None)]*(20*128)+[(-1.5,3.)]*20,
                     options={"maxiter":maxiter,"maxls":30,"ftol":2e-12,"gtol":1e-8,"maxcor":15})
        return res,start

    def save(self,x,path):
        V,t,Bc,errs,loss=self.evaluate(x,details=True)
        A=V@self.Ui
        f=np.load("/work/folded.npz"); d=np.load("/work/geometry.npz")
        Kc=A@(f["K"]/d["gamma"][:,None])
        bc=A@((f["b"]-d["beta"])/d["gamma"])+t
        fb=f["fb"]+self.B@normal_mean(d["tau"])-Bc@normal_mean(t)
        np.savez(path,conv6_w=Kc.reshape(20,128,7,1).astype(np.float64),
                 conv6_b=bc.astype(np.float64),fc1_w=Bc.astype(np.float64),fc1_b=fb.astype(np.float64))
        return {"loss":float(loss),"relative_tensor_residuals":np.sqrt(np.maximum(errs,0)/self.energy),
                "thresholds":t,"coefficient_row_norms":np.linalg.norm(A,axis=1),
                "fc1_column_norms":np.linalg.norm(Bc,axis=0),
                "filter_row_norms":np.linalg.norm(Kc,axis=1),"fc1_bias_norm":np.linalg.norm(fb)}
'''
Path("/work/tensor_factor.py").write_text(code)
exec(compile(code,"tensor_factor.py","exec"))
fac=TensorFactor()
x=fac.initial(0)
loss,g=fac.evaluate(x)
rng=np.random.default_rng(11); direction=rng.normal(size=x.size); direction/=np.linalg.norm(direction)
eps=1e-5
fd=(fac.evaluate(x+eps*direction)[0]-fac.evaluate(x-eps*direction)[0])/(2*eps)
print("tensor objective gradient check",fd,float(g@direction),"initial objective",loss)
best=None
for seed in range(4):
    res,start=fac.optimize(seed,maxiter=1200)
    np.savez(f"/work/factor_seed{seed}.npz",x=res.x,loss=res.fun)
    report=fac.save(res.x,f"/work/tensor_seed{seed}.npz")
    print("seed",seed,"start",start,"iterations",res.nit,"end",res.fun,"status",res.message)
    print(report)
    if best is None or res.fun<best[0]: best=(res.fun,seed)
print("lowest weight-tensor objective",best)
