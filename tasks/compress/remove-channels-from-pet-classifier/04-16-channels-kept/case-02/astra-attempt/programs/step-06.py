# WHY: Optimize only a coupled least-squares decomposition of supplied weight-product tensors.
from pathlib import Path
code = r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.optimize import minimize
import time

class TensorDecomposition:
    def __init__(self, pooling=True, degree=8, ridge=1e-6):
        z=np.load("/work/tensor_setup.npz")
        self.U=z["U"]; self.E=z["E"]; self.G=z["G"]
        self.gamma=z["gamma"]; self.beta=z["beta"]; self.C=z["C"]
        self.degree=degree
        self.rho=z["rho"][:degree] if pooling else np.ones(degree)
        self.ct=z["coeff"][:degree]
        self.local=z["local"][:degree]
        self.const=float(self.rho@self.local)
        self.ridge=ridge
        L=(self.E*self.ct[0][None,:])@self.U
        self.lu,self.ls,self.lv=np.linalg.svd(L,full_matrices=False)

    def coefficients(self,t):
        ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
        c=np.empty((self.degree,len(t))); dc=np.empty_like(c)
        c[0]=ndtr(t); dc[0]=ph
        for m in range(2,self.degree+1):
            den=np.sqrt(factorial(m))
            c[m-1]=ph*eval_hermitenorm(m-2,-t)/den
            dc[m-1]=ph*eval_hermitenorm(m-1,-t)/den
        return c,dc

    def calc(self,x,detail=False):
        X=x[:-16].reshape(16,128); t=x[-16:]
        norm=np.linalg.norm(X,axis=1)
        V=X/norm[:,None]
        cs,ds=self.coefficients(t)
        vv=V@V.T; vu=V@self.U.T
        ss=np.zeros((16,16)); st=np.zeros((16,128))
        pss=np.ones_like(vv); pst=np.ones_like(vu)
        for m in range(self.degree):
            pss*=vv; pst*=vu
            ss+=self.rho[m]*np.outer(cs[m],cs[m])*pss
            st+=self.rho[m]*np.outer(cs[m],self.ct[m])*pst
        Q=self.E@st.T
        A=np.linalg.solve(ss+self.ridge*np.eye(16),Q.T).T
        loss=self.const-np.sum(A*Q)
        aa=A.T@A; ae=A.T@self.E
        dss=np.zeros_like(vv); dst=np.zeros_like(vu); dt=np.zeros(16)
        pss=np.ones_like(vv); pst=np.ones_like(vu)
        residuals=[]
        for m in range(self.degree):
            r=self.rho[m]
            dss+=r*(m+1)*aa*np.outer(cs[m],cs[m])*pss
            dst-=2*r*(m+1)*ae*np.outer(cs[m],self.ct[m])*pst
            pss=pss*vv; pst=pst*vu
            dt+=2*r*ds[m]*((aa*pss)@cs[m]-(ae*pst)@self.ct[m])
            if detail:
                residuals.append(self.local[m]+np.sum(aa*np.outer(cs[m],cs[m])*pss)
                    -2*np.sum(ae*np.outer(cs[m],self.ct[m])*pst))
        dV=2*dss@V+dst@self.U
        dX=(dV-(dV*V).sum(1)[:,None]*V)/norm[:,None]
        grad=np.r_[dX.ravel(),dt]/self.const
        if detail:
            return dict(loss=loss/self.const,V=V,t=t,A=A,
                        residuals=np.array(residuals),norms=norm,
                        gram_eig=np.linalg.eigvalsh(ss))
        return loss/self.const,grad

    def initial(self,kind="linear",seed=0):
        rng=np.random.default_rng(seed)
        if kind=="linear":
            V=self.lv[:16].copy()
            signs=rng.choice([-1.,1.],16)
            V*=signs[:,None]
            t=np.full(16,2.8)
        elif kind=="paired":
            V=np.concatenate([self.lv[:8],-self.lv[:8]],axis=0)
            t=np.zeros(16)
        elif kind=="mixed":
            V=np.concatenate([self.lv[:10],-self.lv[:6]],axis=0)
            t=np.r_[np.full(10,.8),np.full(6,.0)]
            V+=rng.normal(size=V.shape)*.015
        else:
            raise ValueError(kind)
        return np.r_[V.ravel(),t]

    def save(self,x,path):
        d=self.calc(x,True)
        V,t,Ag=d["V"],d["t"],d["A"]
        R=np.linalg.solve(self.U.T,V.T).T/self.gamma[None,:]
        B=R@self.C
        A=np.linalg.solve(self.G,Ag)
        z=np.load("/work/folded.npz")
        ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
        mu_student=ph+t*ndtr(t)
        ts=self.beta/self.gamma
        mu_source=self.gamma*np.exp(-ts*ts/2)/np.sqrt(2*np.pi)+self.beta*ndtr(ts)
        cb=R@(z["b"]-self.beta)+t
        fb=z["f"]+z["F"]@mu_source-A@mu_student
        np.savez(path,conv6_w=B.reshape(16,128,7,1).astype(np.float64),
                 conv6_b=cb.astype(np.float64),fc1_w=A.astype(np.float64),
                 fc1_b=fb.astype(np.float64))
        return d

def run(kind="linear",seed=0,maxiter=1500,pooling=True,tag="trial"):
    obj=TensorDecomposition(pooling=pooling)
    x0=obj.initial(kind,seed)
    print(tag,"initial weight-tensor residual",obj.calc(x0)[0],flush=True)
    start=time.time()
    it=[0]
    def cb(x):
        it[0]+=1
        if it[0]%200==0:
            print(tag,"iteration",it[0],"residual",obj.calc(x)[0],flush=True)
    res=minimize(obj.calc,x0,jac=True,method="L-BFGS-B",
                 bounds=[(None,None)]*(16*128)+[(-2.5,5.)]*16,
                 callback=cb,options=dict(maxiter=maxiter,ftol=1e-12,gtol=2e-7,maxcor=30))
    d=obj.save(res.x,f"/work/{tag}.npz")
    np.save(f"/work/{tag}_params.npy",res.x)
    print(tag,"finished",res.message,"iterations",res.nit,"seconds",time.time()-start)
    print("weight tensor residual",d["loss"],"by order",d["residuals"])
    print("thresholds",np.round(d["t"],4),"coefficient Gram eigenvalue range",d["gram_eig"][[0,-1]])
    return d
'''
Path("/work/tensor_compress.py").write_text(code)
import sys
sys.path.insert(0,"/work")
from tensor_compress import TensorDecomposition, run
import numpy as np
obj=TensorDecomposition()
x=obj.initial()
val,grad=obj.calc(x)
rng=np.random.default_rng(91)
for _ in range(3):
    direction=rng.normal(size=x.size); direction/=np.linalg.norm(direction)
    eps=1e-5
    numeric=(obj.calc(x+eps*direction)[0]-obj.calc(x-eps*direction)[0])/(2*eps)
    print("Weight-objective gradient check:",numeric,float(grad@direction))
run("linear",0,1500,True,"tensor_linear0")
